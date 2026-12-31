#pragma once
#include <ESP32Servo.h>
#include <stdint.h>
enum digits : uint8_t {
    THUMB = 0,
    INDEX = 1,
    MIDDLE = 2,
    RING = 3,
    PINKIE = 4
};

struct Digits {
    Servo thumb;
    Servo index;
    Servo middle;
    Servo ring;
    Servo pinkie;
};

struct handPosition {
    uint8_t thumb;
    uint8_t index;
    uint8_t middle;
    uint8_t ring;
    uint8_t pinkie;
};

static constexpr uint32_t MOVE_DELAY_MS = 500; // these vals all need verification on hardware
static handPosition REST_POS = {.thumb = 10, .index = 10, .middle = 10, .ring = 10, .pinkie = 10};
static handPosition OPEN_HAND_POS = {.thumb = 0, .index = 0, .middle = 0, .ring = 0, .pinkie = 0};
static handPosition FIST_POS = {.thumb = 180, .index = 180, .middle = 180, .ring =180, .pinkie = 180};
static handPosition THREE_POS = {.thumb = 180, .index = 0, .middle = 0, .ring =0, .pinkie = 180};
static handPosition CHAKA_POS = {.thumb = 0, .index = 180, .middle = 180, .ring = 180, .pinkie = 0};


enum gesture : uint8_t {
    REST = 0,
    OPEN_HAND = 1,
    FIST = 2,
    THREE = 5,
    CHAKA = 6, // for consistency give same enum as class ids
};

void make_gesture(gesture g, Digits &hand);
void set_gesture(gesture next_g, gesture &current_g, Digits &hand);
