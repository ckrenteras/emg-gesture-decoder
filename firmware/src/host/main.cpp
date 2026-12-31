#include <Arduino.h>
#include <vector>
#include <ArduinoEigenDense.h>
#include "secrets.h" 
#include "read_emg.h" 
#include "feature_extraction.h"
#include "calibration.h"
#include "pred.h"
#include "wifi.h"
#include "protocol.h"

// ====== settings =====

const size_t REST_CALIBRATION_WINDOWS = 49; // ~5 s
const size_t GESTURE_CALIBRATION_WINDOWS = 46;  // ~4.5 s per active gesture
const uint32_t COUNTDOWN_SECONDS = 3;
const uint32_t STATUS_INTERVAL_MS = 1000; // avoid timeout during calibration
const uint32_t POLL_INTERVAL_MS  = 50; // how often to check for client check-ins

// pred_realtime.py discards the first 400 samples after each prompt (get_features(raw[400:]))
// match that here after each flush by skipping the first 2 windows
const size_t WINDOWS_TO_SKIP = WINDOW / STEP;

// increased from 10—still too much jitter at 10 windows, ~1.5s
const size_t NUM_WINDOWS_FOR_VOTE = 15;


// ====== fsm =====
enum State {
    WAIT_CONNECT, 
    COUNTDOWN, 
    CALIBRATE,
    RUNNING
};

State state = WAIT_CONNECT;

uint32_t state_start_ms = 0;
uint32_t last_status_ms = 0;
uint32_t last_poll_ms = 0;
size_t windows_to_skip = 0;

// ===== calibration ======

std::vector<int> calib_order; // [rest_id, gesture ids...], order of gestures for calibratioin
size_t step = 0; // index into calib_order, 0 = rest
std::vector<std::vector<float>> step_samples(NUM_FEATURES); // [feature][window], reused each step

std::vector<float> rest_median, rest_mad, rest_mean;
MatrixXd centroids;
lda_model model;

// ==== prediction =====

std::vector<std::vector<float>> recent_windows;
size_t recent_head = 0;

// === misc helpers ===
size_t column_for(int class_id) { 
    for (int i = 0; i < MODEL_NUM_CLASSES; i++) {
        if (MODEL_CLASS_IDS[i] == class_id) {
            return i;
        }
    }
    return 0;
}

void collect_into(std::vector<std::vector<float>>& dest, const std::vector<float>& values) {
    for (size_t i = 0; i < values.size(); i++) {
        dest[i].push_back(values[i]);
    }
}

void clear_step_samples() {
    for (auto& f : step_samples) {
        f.clear();
    }
}

void enter(State s) {
    state = s;
    state_start_ms = millis();
    last_status_ms = state_start_ms - STATUS_INTERVAL_MS;
}

void status_update(uint32_t time_now, DeviceState st, uint8_t countdown) {
    if (time_now - last_status_ms < STATUS_INTERVAL_MS) { 
        return;
    }
    last_status_ms = time_now;
    send_status(st, calib_order[step], countdown, ERR_NONE);
}

void start_fresh_windows() {  // drop buffered samples and the first windows after a prompt
    flush_samples();
    windows_to_skip = WINDOWS_TO_SKIP;
}

// ====== calibration steps ======

void finish_step() {
    size_t n = step_samples[0].size();
    if (step == 0) {
        // rest: baseline stats for z-scoring plus rest centroid
        auto stats = get_rest_stats(step_samples, NUM_FEATURES, n);
        rest_median = stats[0];
        rest_mad = stats[1];
        rest_mean = stats[2];
        std::vector<float> rest_center = apply_baseline_calibration(rest_mean, rest_median, rest_mad);
        for (int i = 0; i < NUM_FEATURES; i++) {
            centroids(i, column_for(calib_order[0])) = rest_center[i]; 
        }
    } 
    else {
        // gesture: centroid of its (already calibrated) windows
        std::vector<std::vector<std::vector<float>>> single_class = {step_samples};
        auto c = get_live_centroids(single_class, NUM_FEATURES, n, 1)[0];
        for (int i = 0; i < NUM_FEATURES; i++) {
            centroids(i, column_for(calib_order[step])) = c[i];
        }
    }
    clear_step_samples();
    step++;

    if (step < calib_order.size()) {
        enter(COUNTDOWN); // next gesture
    } 
    else {
        load_lda_model(model, centroids); // all done
        recent_windows.clear();
        recent_head = 0;
        start_fresh_windows();
        send_status(ST_RUNNING, 0, 0, ERR_NONE);
        enter(RUNNING);
    }
}

// === in running ====

void predict_and_send(const std::vector<float>& features) {
    std::vector<float> calibrated = apply_baseline_calibration(features, rest_median, rest_mad);

    if (recent_windows.size() < NUM_WINDOWS_FOR_VOTE) {
        recent_windows.push_back(calibrated);
    } 
    else {
        recent_windows[recent_head] = calibrated; // overwrite the oldest
        recent_head = (recent_head + 1) % NUM_WINDOWS_FOR_VOTE;
    }
    if (recent_windows.size() < NUM_WINDOWS_FOR_VOTE) {
        return; 
    } // not enough history yet

    VectorXd x = VectorXd::Zero(NUM_FEATURES);
    for (const auto& w : recent_windows) {
        for (int i = 0; i < NUM_FEATURES; i++) {
            x(i) += w[i];  // explicit float->double copy, Eigen::Map can't alias floats as VectorXd
        }
    }
    x /= static_cast<double>(recent_windows.size());

    LdaResult r = predict(x, model);
    send_prediction(r.label, static_cast<uint8_t>(lround(r.confidence * 255)));
}

// ===== fsm runer =====

void update_state(uint32_t now, const std::vector<float>* window) {
    switch (state) {
        case WAIT_CONNECT:
            if (has_clients())  {
                enter(COUNTDOWN);
                break;
            }
            break;

        case COUNTDOWN: {
            if (!has_clients()) { 
                enter(WAIT_CONNECT); 
                break; 
            }
            uint32_t elapsed_s = (now - state_start_ms) / 1000;
            if (elapsed_s >= COUNTDOWN_SECONDS) {
                start_fresh_windows();
                enter(CALIBRATE);
                break;
            } 
            else {
                status_update(now, ST_CALIB_COUNTDOWN, COUNTDOWN_SECONDS - elapsed_s);
                break;
            } 
        }

        case CALIBRATE: {
            if (!has_clients()) { 
                clear_step_samples(); 
                enter(WAIT_CONNECT); 
                break; 
            }
            status_update(now, ST_CALIB_HOLD, 0);
            if (window) {
                collect_into(step_samples, step == 0 ? *window
                             : apply_baseline_calibration(*window, rest_median, rest_mad));
                size_t needed = (step == 0) ? REST_CALIBRATION_WINDOWS : GESTURE_CALIBRATION_WINDOWS;
                if (step_samples[0].size() >= needed) finish_step();
            }
            break;
        }

        case RUNNING:
            if (window) {
                predict_and_send(*window);
            }
            break;
    }
}

void setup() {
    Serial.begin(115200);

    calib_order.push_back(MODEL_CLASS_IDS[MODEL_REST_INDEX]); // rest first
    for (int i = 0; i < MODEL_NUM_CLASSES; i++) {
        if (i != MODEL_REST_INDEX) calib_order.push_back(MODEL_CLASS_IDS[i]);
    }
    centroids = MatrixXd(NUM_FEATURES, MODEL_NUM_CLASSES);
    delay(2000);
    while (!start_host_net(AP_SSID, AP_PASSWORD)) {
        delay(1000); // keep trying to connect
    }
    // started after the blocking AP start so the ring buffer doesn't overflow during it
    start_sampling();
    enter(WAIT_CONNECT);
}

void loop() {
    read_available_samples(); // keep the ISR ring buffer drained

    uint32_t now = millis();
    if (now - last_poll_ms >= POLL_INTERVAL_MS) {
        last_poll_ms = now;
        poll_clients();
    }
    const std::vector<float>* window = nullptr;
    if (extractor.features_ready()) {
        if (windows_to_skip > 0) windows_to_skip--;
        else window = &extractor.get_features();
    }
    update_state(now, window);
    extractor.clear_features_ready();
}