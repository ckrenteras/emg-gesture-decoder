#include "read_emg.h"
#include <Arduino.h>
#include <vector>

const int PINS[NUM_CHANNELS] = {A0, A1}; // pins 14 and 15 on the Teensy 4.1
const uint32_t SAMPLE_PERIOD_US = static_cast<uint32_t>(1000000 / SAMPLE_RATE); // 500 us at 2 kHz
const size_t RING_SIZE = 1024; // ~0.5 s of slack if loop() stalls (e.g. WiFi send)

IntervalTimer sampleTimer;
volatile uint16_t ring[RING_SIZE][NUM_CHANNELS]; // one row per sample time, one column per channel
volatile size_t ringHead = 0; // written only by the ISR
size_t ringTail = 0; // read only by loop()

MultiChannelExtractor extractor;

void sampleIsr() {
    for (int c = 0; c < NUM_CHANNELS; c++) {
        ring[ringHead][c] = analogRead(PINS[c]);
    }
    ringHead = (ringHead + 1) % RING_SIZE;
}

void startSampling() {
    analogReadResolution(static_cast<unsigned int>(BITS)); // 10-bit same as training data
    sampleTimer.begin(sampleIsr, SAMPLE_PERIOD_US);
}

void flushSamples() {
    ringTail = ringHead;
    extractor.resetWindows();
}

// stops as soon as a window completes so loop() handles every window; the rest stays
// in the ring for the next call
void readAvailableSamples() {
    size_t head = ringHead;
    while (ringTail != head) {
        uint16_t sample[NUM_CHANNELS];
        for (int c = 0; c < NUM_CHANNELS; c++) {
            sample[c] = ring[ringTail][c];
        }
        ringTail = (ringTail + 1) % RING_SIZE;
        if (extractor.pushSample(sample)) {
            return;
        }
    }
}
