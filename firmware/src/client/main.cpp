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
PredictionPacket predictionPkt;
StatusPacket statusPkt;
uint32_t lastCheckMs = 0;
gesture currentGesture = REST;

void attachServo(Servo &servo, int pin) {
    servo.setPeriodHertz(50);
    servo.attach(pin, 500, 2400); // confirm PWM and freq values for servos
}

          
void setup() {
    Serial.begin(115200);
    attachServo(hand.thumb, THUMB_PIN);
    attachServo(hand.index, INDEX_PIN);
    attachServo(hand.middle, MIDDLE_PIN);
    attachServo(hand.ring, RING_PIN);
    attachServo(hand.pinkie, PINKIE_PIN);
    makeGesture(REST, hand);
    while (!startClientNetwork(AP_SSID, AP_PASSWORD, udp, UDP_PORT)) {
        Serial.println("Retrying connect...");
    }
}

void loop() {
    if ((millis() - lastCheckMs) >= CLIENT_CHECK_MS) {
        lastCheckMs = millis();
        sendClientCheck(udp);
    }

    bool gotPrediction = false;
    int pktType;
    while ((pktType = pollPacket(udp, statusPkt, predictionPkt)) != 0) {
        if (pktType == PKT_PREDICT) gotPrediction = true;
    }

    if (isHostTimedOut()) {
        setGesture(REST, currentGesture, hand);
    } 
    else if (gotPrediction) {
        setGesture(static_cast<gesture>(predictionPkt.gestureId), currentGesture, hand);
    }
}