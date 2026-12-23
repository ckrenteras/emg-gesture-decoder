#include "read_emg.h"
#include <Arduino.h>
#include <vector>

const int PINS[NUM_CHANNELS] = {A0, A1}; // pins 14 and 15 on the Teensy 4.1
const uint32_t SAMPLE_PERIOD_US = static_cast<uint32_t>(1000000 / SAMPLE_RATE); // 500 us at 2 kHz
const size_t RING_SIZE = 1024; // ~0.5 s of slack if loop() stalls (e.g. WiFi send)

IntervalTimer sample_timer;
volatile uint16_t ring[RING_SIZE][NUM_CHANNELS]; // one row per sample time, one column per channel
volatile size_t ring_head = 0; // written only by the ISR
size_t ring_tail = 0; // read only by loop()

MultiChannelExtractor extractor;

void sample_isr() {
    for (int c = 0; c < NUM_CHANNELS; c++) {
        ring[ring_head][c] = analogRead(PINS[c]);
    }
    ring_head = (ring_head + 1) % RING_SIZE;
}

void start_sampling() {
    analogReadResolution(static_cast<unsigned int>(BITS)); // 10-bit same as training data
    sample_timer.begin(sample_isr, SAMPLE_PERIOD_US);
}

void flush_samples() {
    ring_tail = ring_head;
    extractor.reset_windows();
}

// stops as soon as a window completes so loop() handles every window; the rest stays
// in the ring for the next call
void read_available_samples() {
    size_t head = ring_head;
    while (ring_tail != head) {
        uint16_t sample[NUM_CHANNELS];
        for (int c = 0; c < NUM_CHANNELS; c++) {
            sample[c] = ring[ring_tail][c];
        }
        ring_tail = (ring_tail + 1) % RING_SIZE;
        if (extractor.push_sample(sample)) {
            return;
        }
    }
}
