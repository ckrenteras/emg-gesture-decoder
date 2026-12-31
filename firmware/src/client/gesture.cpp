#include <ESP32Servo.h>
#include "gesture.h"

static void move_to(const handPosition &target, Digits &hand) {
    hand.thumb.write(REST_POS.thumb);   // clear the fingers
    delay(MOVE_DELAY_MS);
    hand.index.write(target.index);
    hand.middle.write(target.middle);
    hand.ring.write(target.ring);
    hand.pinkie.write(target.pinkie);
    delay(MOVE_DELAY_MS);
    hand.thumb.write(target.thumb);
}

void make_gesture(gesture g, Digits &hand) {
    switch (g) {
        case REST: move_to(REST_POS, hand); break;
        case OPEN_HAND: move_to(OPEN_HAND_POS, hand); break;
        case FIST: move_to(FIST_POS, hand); break;
        case THREE: move_to(THREE_POS, hand); break;
        case CHAKA: move_to(CHAKA_POS, hand); break;
        default: break; // unknown ID: dont move
    }
}

void set_gesture(gesture next_g, gesture &current_g, Digits &hand) {
    if (next_g == current_g)  { 
        return;
    }
    make_gesture(next_g, hand);
    current_g = next_g;
}