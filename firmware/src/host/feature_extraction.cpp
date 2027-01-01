#include "feature_extraction.h"
#include <stdio.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>


float adcToVolts(float adc, float vref, float bits) {
    return (adc * vref) / (std::pow(2, bits) - 1);
}

float rms(std::vector<float> v, size_t vSize) {
    float meanSqr = 0.0;
    for (size_t i = 0; i < vSize; i++) {
        meanSqr += std::pow(v[i], 2);
    } 
    meanSqr /= vSize;
    return std::pow(meanSqr, 0.5);
}

float wfl(std::vector<float> v, size_t vSize) {
    float len = 0.0;
    for (size_t i = 0; i < vSize - 1; i++) {
        len += std::abs(v[i + 1] - v[i]);
    }
    return len;
}

float stdDev(std::vector<float> v, size_t vSize) {
    float mean = std::accumulate(v.begin(), v.end(), 0.0) / vSize;
    float var = 0.0;
    for (size_t i = 0; i < vSize; i++) {
        var += std::pow(v[i] - mean, 2);
    }
    var /= (vSize - 1);
    return std::pow(var, 0.5);
}

float meanAbsVal(std::vector<float> v, size_t vSize) {
   float meanAbs = 0.0;
    for (size_t i = 0; i < vSize; i++) {
        meanAbs += std::abs(v[i]);
    }
    return meanAbs /= vSize;
}

float minAbsVal(std::vector<float> v, size_t vSize) {
    float min;
    for (size_t i = 0; i < vSize; i++) {
        float currentAbs = std::abs(v[i]);
        if (i == 0) {
            min = currentAbs;
        }

        else {
            if (currentAbs < min) {
                min = currentAbs;
            }
        }
    }
    return min;
}

float maxAbsVal(std::vector<float> v, size_t vSize) {
    float max;
    for (size_t i = 0; i < vSize; i++) {
        float currentAbs = std::abs(v[i]);
        if (i == 0) {
            max = currentAbs;
        }

        else {
            if (currentAbs > max) {
                max = currentAbs;
            }
        }
    }
    return max;
}

float zc(std::vector<float> v, size_t vSize, float prevSample) {
    // pred_realtime.py counts the crossing into the window's first sample too
    int zc = 0;
    float prev = prevSample;
    for (size_t i = 0; i < vSize; i++) {
        if (prev * v[i] < 0) {
            zc++;
        }
        prev = v[i];
    }
    return zc;
}

std::vector<float> powerSpectrum(const std::vector<float>& v, size_t vSize,
    const std::vector<float>& cosTable, const std::vector<float>& sinTable) {
    // not using fft here becase arm_rfft only accepts vectors lengths that
    // are powers of 2, zero padding would shift bins so just doing it directly
    std::vector<float> power(vSize / 2 + 1);
    for (size_t k = 0; k < power.size(); k++) {
        float re = 0.0f;
        float im = 0.0f;
        size_t idx = 0; // (k * n) mod vSize
        for (size_t n = 0; n < vSize; n++) {
            re += v[n] * cosTable[idx];
            im -= v[n] * sinTable[idx];
            idx += k;
            if (idx >= vSize) {
                idx -= vSize;
            }
        }
        power[k] = re * re + im * im;
    }
    return power;
}

float meanFreq(std::vector<float> freqs, std::vector<float> power, size_t numBins) {
    float meanFreq = 0.0;
    for (size_t i = 0; i < numBins; i++) {
        meanFreq += freqs[i] * power[i];
    }
    float total = std::accumulate(power.begin(), power.end(), 0.0);
    if (total <= 0.0f) {
        return 0.0f;
    }
    return meanFreq / total;
}

float medianFreq(std::vector<float> freqs, std::vector<float> power, size_t numBins) {
    // freqs[np.searchsorted(cum_power, cum_power[-1] / 2)]: first bin reaching half the power
    std::vector<float> cumSum(numBins);
    for (size_t i = 0; i < numBins; i++) {
        cumSum[i] = power[i];
        if (i != 0) {
            cumSum[i] += cumSum[i - 1];
        }
    }
    float halfPower = cumSum[numBins - 1] / 2;
    for (size_t i = 0; i < numBins; i++) {
        if (cumSum[i] >= halfPower) {
            return freqs[i];
        }
    }
    return freqs[numBins - 1];
}

float ssc(std::vector<float> v, size_t vSize) {
    std::vector<float> diffs(vSize - 1);
    float ssc = 0.0;
    for (size_t i = 0; i < vSize - 1; i++) {
        diffs[i] = v[i+1] - v[i];
        if (i != 0) {
            if (diffs[i - 1] * diffs[i] < 0) {
                ssc++;
            }
        }
    }
    return ssc;
}

float wamp(std::vector<float> v, size_t vSize, float wampThresh) {
    std::vector<float> absDiffs(vSize - 1);
    float wamp = 0.0;
    for (size_t i = 0; i < vSize - 1; i++) {
        absDiffs[i] = std::abs(v[i+1] - v[i]);
        if (absDiffs[i] > wampThresh) {
            wamp++;
        }
    }
    return wamp;
}

RealtimeFeatureExtractor::RealtimeFeatureExtractor(size_t windowSz, size_t overlap, float refV,
    float numBits, float wampThreshold) {
    windowSize = windowSz;
    stepSize = windowSize - overlap;
    historyLen = windowSize + 1;
    vref = refV;
    bits = numBits;
    thresh = wampThreshold;
    // doubled so any window is one continuous read (no index wrapping on reads)
    buffer.resize(historyLen * 2, 0.0f);
    features.resize(FEATURES_PER_CHANNEL, 0.0f);
    
    // DFT below, as fft is only compatible with window sizes that are powers of 2
    // f_n = f_s / 2 = 1kHz
    // delta f = f_s / windowSize = 5Hz (2k/400)
    // thus we need [0, 201] frequency bins k
    freqs.resize(windowSize / 2 + 1, 0.0f);
    for (size_t i = 0; i < freqs.size(); i++) {
        freqs[i] = i * SAMPLE_RATE / windowSize;
    }
    cosTable.resize(windowSize); // avoid re-computing sin and cos vals for DFT at each call
    sinTable.resize(windowSize);
    for (size_t i = 0; i < windowSize; i++) {
        // There are windowSize achieveable cos/sin values
        // this is cuz DFT uses sums of terms cos(2pi * k*n/N) where k is index of selected freq
        double angle = 2.0 * M_PI * i / windowSize;
        cosTable[i] = std::cos(angle);
        sinTable[i] = std::sin(angle);
    }

    lowpass.configure(ButterworthFilter::LOWPASS, LOW_PASS_FREQ, SAMPLE_RATE);
    highpass.configure(ButterworthFilter::HIGHPASS, HIGH_PASS_FREQ, SAMPLE_RATE);
    notch.configure(NOTCH_FREQ, NOTCH_Q, SAMPLE_RATE);
}

bool RealtimeFeatureExtractor::pushSample(float adc) {
    float sample = notch.process(highpass.process(lowpass.process(adcToVolts(adc, vref, bits))));

    buffer[writeHead] = sample;
    buffer[historyLen + writeHead] = sample;

    writeHead = (writeHead + 1) % historyLen; // write head is always within first half of buffer
    numNewSamples++;

    // pandas rolling(window, step) evaluates at rows 0, step, 2*step..., so the first full
    // window ends at row "window" (samples 1 to 400), not at row window - 1. Match that alignment here
    // Check if we have the full 401 samples to pull from
    if (!pushedFirstWindow && (numNewSamples >= historyLen)) {
        pushedFirstWindow = true;
        numNewSamples = 0;
        extractWindow();
        return true;
    }
    else if (numNewSamples >= stepSize && pushedFirstWindow) {
        numNewSamples = 0;
        extractWindow();
        return true;
    }
    else {
        return false;
    }
}

void RealtimeFeatureExtractor::resetWindows() {
    numNewSamples = 0;
    hasNewFeatures = false;
    pushedFirstWindow = false;
}

const std::vector<float>& RealtimeFeatureExtractor::getFeatures() const { 
    return features; 
}

bool RealtimeFeatureExtractor::featuresReady() const {
    return hasNewFeatures; 
}

void RealtimeFeatureExtractor::clearFeaturesReady() {
    hasNewFeatures = false;
}

void RealtimeFeatureExtractor::extractWindow() {
    // oldest entry is the sample just before the window (always present given the
    // alignment above)
    float prevSample = buffer[writeHead];
    std::vector<float> currentWindow(windowSize);

    for (size_t i = 0; i < windowSize; i++) {
        currentWindow[i] = buffer[writeHead + 1 + i];
    }

    processFeatures(currentWindow, prevSample);

}

void RealtimeFeatureExtractor::processFeatures(const std::vector<float>& window, float prevSample) {
    // window is already in volts and filtered (pushSample)
    float windowRms = rms(window, windowSize);
    float windowWfl = wfl(window, windowSize);
    float windowStd = stdDev(window, windowSize);
    float windowMav = meanAbsVal(window, windowSize);
    float windowMinAv = minAbsVal(window, windowSize);
    float windowMaxAv = maxAbsVal(window, windowSize);
    float windowZc = zc(window, windowSize, prevSample);
    float windowSsc = ssc(window, windowSize);

    std::vector<float> powers = powerSpectrum(window, windowSize, cosTable, sinTable);
    float windowMeanFreq = meanFreq(freqs, powers, freqs.size());
    float windowMedianFreq = medianFreq(freqs, powers, freqs.size());
    // must match FEATURE_COLS order in python/train_models_v4.py (see model_params.h)
    features = {windowRms, windowWfl, windowMav, windowMaxAv, windowMinAv,
    windowStd, windowZc, windowMeanFreq, windowMedianFreq, windowSsc};
    hasNewFeatures = true;
}


// ======== multi channel ========

MultiChannelExtractor::MultiChannelExtractor() : combinedFeatures(NUM_FEATURES, 0.0f) {
    channels.reserve(NUM_CHANNELS);
    for (int c = 0; c < NUM_CHANNELS; c++) {
        channels.emplace_back(WINDOW, WINDOW - STEP, VREF, BITS, WAMP_THRESH);
    }
}

bool MultiChannelExtractor::pushSample(const uint16_t* adc) {
    // every channel gets the same number of samples, so they all finish a window
    // on the same call
    bool done = false;
    for (int c = 0; c < NUM_CHANNELS; c++) {
        done = channels[c].pushSample(adc[c]);
    }
    if (!done) {
        return false;
    }
    for (int c = 0; c < NUM_CHANNELS; c++) {
        const std::vector<float>& f = channels[c].getFeatures();
        std::copy(f.begin(), f.end(), combinedFeatures.begin() + c * FEATURES_PER_CHANNEL);
        channels[c].clearFeaturesReady();
    }
    ready = true;
    return true;
}

const std::vector<float>& MultiChannelExtractor::getFeatures() const { 
    return combinedFeatures; 
}

bool MultiChannelExtractor::featuresReady() const {
    return ready;
}

void MultiChannelExtractor::clearFeaturesReady() {
    ready = false;
}

void MultiChannelExtractor::resetWindows() {
    for (auto& ch : channels) {
        ch.resetWindows();
    }
    ready = false;
}
