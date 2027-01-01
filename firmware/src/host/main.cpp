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

uint32_t stateStartMs = 0;
uint32_t lastStatusMs = 0;
uint32_t lastPollMs = 0;
size_t windowsToSkip = 0;

// ===== calibration ======

std::vector<int> calibOrder; // [restId, gesture ids...], order of gestures for calibratioin
size_t step = 0; // index into calibOrder, 0 = rest
std::vector<std::vector<float>> stepSamples(NUM_FEATURES); // [feature][window], reused each step

std::vector<float> restMedian, restMad, restMean;
MatrixXd centroids;
LdaModel model;

// ==== prediction =====

std::vector<std::vector<float>> recentWindows;
size_t recentHead = 0;

// === misc helpers ===
size_t columnFor(int classId) { 
    for (int i = 0; i < MODEL_NUM_CLASSES; i++) {
        if (MODEL_CLASS_IDS[i] == classId) {
            return i;
        }
    }
    return 0;
}

void collectInto(std::vector<std::vector<float>>& dest, const std::vector<float>& values) {
    for (size_t i = 0; i < values.size(); i++) {
        dest[i].push_back(values[i]);
    }
}

void clearStepSamples() {
    for (auto& f : stepSamples) {
        f.clear();
    }
}

void enter(State s) {
    state = s;
    stateStartMs = millis();
    lastStatusMs = stateStartMs - STATUS_INTERVAL_MS;
}

void statusUpdate(uint32_t timeNow, DeviceState st, uint8_t countdown) {
    if (timeNow - lastStatusMs < STATUS_INTERVAL_MS) { 
        return;
    }
    lastStatusMs = timeNow;
    sendStatus(st, calibOrder[step], countdown, ERR_NONE);
}

void startFreshWindows() {  // drop buffered samples and the first windows after a prompt
    flushSamples();
    windowsToSkip = WINDOWS_TO_SKIP;
}

// ====== calibration steps ======

void finishStep() {
    size_t n = stepSamples[0].size();
    if (step == 0) {
        // rest: baseline stats for z-scoring plus rest centroid
        auto stats = getRestStats(stepSamples, NUM_FEATURES, n);
        restMedian = stats[0];
        restMad = stats[1];
        restMean = stats[2];
        std::vector<float> restCenter = applyBaselineCalibration(restMean, restMedian, restMad);
        for (int i = 0; i < NUM_FEATURES; i++) {
            centroids(i, columnFor(calibOrder[0])) = restCenter[i]; 
        }
    } 
    else {
        // gesture: centroid of its (already calibrated) windows
        std::vector<std::vector<std::vector<float>>> singleClass = {stepSamples};
        auto c = getLiveCentroids(singleClass, NUM_FEATURES, n, 1)[0];
        for (int i = 0; i < NUM_FEATURES; i++) {
            centroids(i, columnFor(calibOrder[step])) = c[i];
        }
    }
    clearStepSamples();
    step++;

    if (step < calibOrder.size()) {
        enter(COUNTDOWN); // next gesture
    } 
    else {
        loadLdaModel(model, centroids); // all done
        recentWindows.clear();
        recentHead = 0;
        startFreshWindows();
        sendStatus(ST_RUNNING, 0, 0, ERR_NONE);
        enter(RUNNING);
    }
}

// === in running ====

void predictAndSend(const std::vector<float>& features) {
    std::vector<float> calibrated = applyBaselineCalibration(features, restMedian, restMad);

    if (recentWindows.size() < NUM_WINDOWS_FOR_VOTE) {
        recentWindows.push_back(calibrated);
    } 
    else {
        recentWindows[recentHead] = calibrated; // overwrite the oldest
        recentHead = (recentHead + 1) % NUM_WINDOWS_FOR_VOTE;
    }
    if (recentWindows.size() < NUM_WINDOWS_FOR_VOTE) {
        return; 
    } // not enough history yet

    VectorXd x = VectorXd::Zero(NUM_FEATURES);
    for (const auto& w : recentWindows) {
        for (int i = 0; i < NUM_FEATURES; i++) {
            x(i) += w[i];  // explicit float->double copy, Eigen::Map can't alias floats as VectorXd
        }
    }
    x /= static_cast<double>(recentWindows.size());

    LdaResult r = predict(x, model);
    sendPrediction(r.label, static_cast<uint8_t>(lround(r.confidence * 255)));
}

// ===== fsm runer =====

void updateState(uint32_t now, const std::vector<float>* window) {
    switch (state) {
        case WAIT_CONNECT:
            if (hasClients())  {
                enter(COUNTDOWN);
                break;
            }
            break;

        case COUNTDOWN: {
            if (!hasClients()) { 
                enter(WAIT_CONNECT); 
                break; 
            }
            uint32_t elapsedS = (now - stateStartMs) / 1000;
            if (elapsedS >= COUNTDOWN_SECONDS) {
                startFreshWindows();
                enter(CALIBRATE);
                break;
            } 
            else {
                statusUpdate(now, ST_CALIB_COUNTDOWN, COUNTDOWN_SECONDS - elapsedS);
                break;
            } 
        }

        case CALIBRATE: {
            if (!hasClients()) { 
                clearStepSamples(); 
                enter(WAIT_CONNECT); 
                break; 
            }
            statusUpdate(now, ST_CALIB_HOLD, 0);
            if (window) {
                collectInto(stepSamples, step == 0 ? *window
                             : applyBaselineCalibration(*window, restMedian, restMad));
                size_t needed = (step == 0) ? REST_CALIBRATION_WINDOWS : GESTURE_CALIBRATION_WINDOWS;
                if (stepSamples[0].size() >= needed) finishStep();
            }
            break;
        }

        case RUNNING:
            if (window) {
                predictAndSend(*window);
            }
            break;
    }
}

void setup() {
    Serial.begin(115200);

    calibOrder.push_back(MODEL_CLASS_IDS[MODEL_REST_INDEX]); // rest first
    for (int i = 0; i < MODEL_NUM_CLASSES; i++) {
        if (i != MODEL_REST_INDEX) calibOrder.push_back(MODEL_CLASS_IDS[i]);
    }
    centroids = MatrixXd(NUM_FEATURES, MODEL_NUM_CLASSES);
    delay(2000);
    while (!startHostNet(AP_SSID, AP_PASSWORD)) {
        delay(1000); // keep trying to connect
    }
    // started after the blocking AP start so the ring buffer doesn't overflow during it
    startSampling();
    enter(WAIT_CONNECT);
}

void loop() {
    readAvailableSamples(); // keep the ISR ring buffer drained

    uint32_t now = millis();
    if (now - lastPollMs >= POLL_INTERVAL_MS) {
        lastPollMs = now;
        pollClients();
    }
    const std::vector<float>* window = nullptr;
    if (extractor.featuresReady()) {
        if (windowsToSkip > 0) windowsToSkip--;
        else window = &extractor.getFeatures();
    }
    updateState(now, window);
    extractor.clearFeaturesReady();
}