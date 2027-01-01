#pragma once
#include <stdio.h>
#include <stdint.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include "calibration.h"

const float LOW_PASS_FREQ = 500;
const float HIGH_PASS_FREQ = 20;
const float NOTCH_FREQ = 60;
const float NOTCH_Q = 30;
const float SAMPLE_RATE = 2000; // Hz
const size_t WINDOW = 400;
const size_t STEP = 200;
const size_t NUM_FREQ_BINS = WINDOW / 2 + 1; // np.fft.rfft of a 400 sample window
const float WAMP_THRESH = 0.003;
const int NUM_CHANNELS = 2;
const int FEATURES_PER_CHANNEL = 10;
const int NUM_FEATURES = NUM_CHANNELS * FEATURES_PER_CHANNEL; // must equal MODEL_NUM_FEATURES (static_assert in pred.cpp)

const float BITS = 10;
const float VREF = 3.7;


// features
float adcToVolts(float adc, float vref, float bits);

float rms(std::vector<float> v, size_t vSize);
float wfl(std::vector<float> v, size_t vSize);
float stdDev(std::vector<float> v, size_t vSize);
float meanAbsVal(std::vector<float> v, size_t vSize);
float minAbsVal(std::vector<float> v, size_t vSize);
float maxAbsVal(std::vector<float> v, size_t vSize);

float zc(std::vector<float> v, size_t vSize, float prevSample);

std::vector<float> powerSpectrum(const std::vector<float>& v, size_t vSize,
    const std::vector<float>& cosTable, const std::vector<float>& sinTable);

float meanFreq(std::vector<float> freqs, std::vector<float> power, size_t numBins);

float medianFreq(std::vector<float> freqs, std::vector<float> power, size_t numBins);

float ssc(std::vector<float> v, size_t vSize);

float wamp(std::vector<float> v, size_t vSize, float wampThresh);

class RealtimeFeatureExtractor {
private:
    size_t windowSize;
    size_t stepSize;
    size_t historyLen; // window + the one sample before it (for zero crossings)
    std::vector<float> buffer;
    size_t writeHead = 0;
    float vref;
    float bits;
    float thresh;
    std::vector<float> features;
    size_t numNewSamples = 0;
    bool pushedFirstWindow = false;
    std::vector<float> freqs;
    std::vector<float> cosTable;
    std::vector<float> sinTable;
    ButterworthFilter lowpass;
    ButterworthFilter highpass;
    NotchFilter notch;
    bool hasNewFeatures = false;
public:
    RealtimeFeatureExtractor(size_t windowSz, size_t overlap, float refV, float numBits, float wampThreshold);
    const std::vector<float>& getFeatures() const;
    bool featuresReady() const;
    // converts + filters one raw ADC sample; returns true when it completed a window
    bool pushSample(float adc);
    void clearFeaturesReady();
    // restart windowing from scratch (filter state is kept, like pred_realtime.py)
    void resetWindows();
private:
    void extractWindow();
    void processFeatures(const std::vector<float>& window, float prevSample);
};


// one single-channel extractor per channel (each keeps its own filters and history),
// presenting the same interface main.cpp used for the single-channel extractor
class MultiChannelExtractor {
private:
    std::vector<RealtimeFeatureExtractor> channels;
    std::vector<float> combinedFeatures; // channel-major: ch1's features then ch2's, matching FEATURE_COLS
    bool ready = false;
public:
    MultiChannelExtractor();
    // one raw ADC reading per channel, returns true when it completed a window
    bool pushSample(const uint16_t* adc);
    const std::vector<float>& getFeatures() const;
    bool featuresReady() const;
    void clearFeaturesReady();
    void resetWindows();
};