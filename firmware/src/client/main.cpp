#include <Arduino.h>
#include "wifi.h"
#include "protocol.h"
#include "gesture.h"
#include "secrets.h"

enum State {
    WAIT_CONNECT, 
    RUNNING
};

State state = WAIT_CONNECT;
Digits hand;
WiFiUDP udp;
PredictionPacket prediction_pkt;
StatusPacket status_pkt;
uint32_t last_check_ms = 0;
gesture current_gesture = REST;

void attach_servo(Servo &servo, int pin) {
    servo.setPeriodHertz(50);
    servo.attach(pin, 500, 2400); // confirm PWM and freq values for servos
}

          
void setup() {
    Serial.begin(115200);
    attach_servo(hand.thumb, THUMB_PIN);
    attach_servo(hand.index, INDEX_PIN);
    attach_servo(hand.middle, MIDDLE_PIN);
    attach_servo(hand.ring, RING_PIN);
    attach_servo(hand.pinkie, PINKIE_PIN);
    make_gesture(REST, hand);
    while (!start_client_network(AP_SSID, AP_PASSWORD, udp, UDP_PORT)) {
        Serial.println("Retrying connect...");
    }
}

void loop() {
    if ((millis() - last_check_ms) >= CLIENT_CHECK_MS) {
        last_check_ms = millis();
        send_client_check(udp);
    }

    bool got_prediction = false;
    int pkt_type;
    while ((pkt_type = poll_packet(udp, status_pkt, prediction_pkt)) != 0) {
        if (pkt_type == PKT_PREDICT) got_prediction = true;
    }

    if (is_host_timed_out()) {
        set_gesture(REST, current_gesture, hand);
    } 
    else if (got_prediction) {
        set_gesture(static_cast<gesture>(prediction_pkt.gesture_id), current_gesture, hand);
    }
}