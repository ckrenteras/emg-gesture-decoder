#include <ESP32Servo.h>
#include "gesture.h"

static void moveTo(const handPosition &target, Digits &hand) {
    hand.thumb.write(REST_POS.thumb);   // clear the fingers
    delay(MOVE_DELAY_MS);
    hand.index.write(target.index);
    hand.middle.write(target.middle);
    hand.ring.write(target.ring);
    hand.pinkie.write(target.pinkie);
    delay(MOVE_DELAY_MS);
    hand.thumb.write(target.thumb);
}

void makeGesture(gesture g, Digits &hand) {
    switch (g) {
        case REST: moveTo(REST_POS, hand); break;
        case OPEN_HAND: moveTo(OPEN_HAND_POS, hand); break;
        case FIST: moveTo(FIST_POS, hand); break;
        case THREE: moveTo(THREE_POS, hand); break;
        case SHAKA: moveTo(SHAKA_POS, hand); break;
        default: break; // unknown ID: dont move
    }
}

void setGesture(gesture nextG, gesture &currentG, Digits &hand) {
    if (nextG == currentG)  { 
        return;
    }
    makeGesture(nextG, hand);
    currentG = nextG;
}