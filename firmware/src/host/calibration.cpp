#include <iostream>
#include "calibration.h"
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>

// matches scipy.stats.median_abs_deviation(scale='normal'), which pred_realtime.py uses
const float MAD_NORMAL_SCALE = 1.482602218505602f;

// numpy/pandas style median averages the middle two for an even count
static float medianOf(std::vector<float> v) {
    size_t n = v.size();
    auto mid = v.begin() + n / 2;
    std::nth_element(v.begin(), mid, v.end());
    float median = *mid;
    if (n % 2 == 0) {
        median = (*std::max_element(v.begin(), mid) + median) / 2.0f;
    }
    return median;
}

std::vector<std::vector<float>> getRestStats(std::vector<std::vector<float>> features, size_t numFeatures, size_t numSamples) {
    std::vector<std::vector<float>> restStats(3, std::vector<float>(numFeatures));
    for (size_t i = 0; i < numFeatures; i++) {
        const std::vector<float>& feature = features[i];
        float median = medianOf(feature);
        restStats[0][i] = median;

        std::vector<float> devs(numSamples);
        std::transform(feature.begin(), feature.end(), devs.begin(), [median](float x) {
            return std::abs(x - median);
        });
        restStats[1][i] = medianOf(devs) * MAD_NORMAL_SCALE;

        float mean = std::accumulate(feature.begin(), feature.end(), 0.0f) / numSamples;
        restStats[2][i] = mean;
    }

    return restStats;
}

std::vector<std::vector<float>> getLiveCentroids(std::vector<std::vector<std::vector<float>>> featureByClass, size_t numFeatures, 
    size_t numSamples, size_t numClasses) {
    std::vector<std::vector<float>> centroids(numClasses, std::vector<float>(numFeatures));
    for (size_t i = 0; i < numClasses; i++) {
        for (size_t j = 0; j < numFeatures; j++) {
            centroids[i][j] = std::accumulate(featureByClass[i][j].begin(), featureByClass[i][j].end(), 0.0f) / numSamples;
        }
    }

    return centroids;
}

std::vector<float> applyBaselineCalibration(const std::vector<float>& features,
    const std::vector<float>& restMedian, const std::vector<float>& restMad,
    float clip, float eps) {
    std::vector<float> calibrated(features.size());
    for (size_t i = 0; i < features.size(); i++) {
        float z = (features[i] - restMedian[i]) / (restMad[i] + eps);
        calibrated[i] = std::max(-clip, std::min(clip, z));
    }
    return calibrated;
}

// pass-through until configure() is called
ButterworthFilter::ButterworthFilter()
    : b0(1), b1(0), b2(0), a1(0), a2(0), c0(1), c1(0), d1(0) {
    reset();
}

void ButterworthFilter::configure(FilterType type, float cutoffFreq, float sampleRate) {
    // analog prototype (s + 1)(s^2 + s + 1), bilinear transform with prewarping
    const float pi = 3.1415926535f;
    float K = std::tan((pi * cutoffFreq) / sampleRate);
    float K2 = K * K;

    const float Q = 1.0f; // the 2nd order factor of a 3rd order Butterworth
    float norm = 1.0f / (1.0f + (K / Q) + K2);
    if (type == LOWPASS) {
        b0 = K2 * norm;
        b1 = 2.0f * b0;
        b2 = b0;
    }
    else {
        b0 = norm;
        b1 = -2.0f * b0;
        b2 = b0;
    }

    a1 = 2.0f * (K2 - 1.0f) * norm;
    a2 = (1.0f - (K / Q) + K2) * norm;

    float norm1 = 1.0f / (1.0f + K);
    if (type == LOWPASS) {
        c0 = K * norm1;
        c1 = c0;
    }
    else {
        c0 = norm1;
        c1 = -norm1;
    }
    d1 = (K - 1.0f) * norm1;
}

float ButterworthFilter::process(float x0) {
    float y0 = (b0 * x0) + (b1 * x1) - (a1 * y1) + (b2 * x2) - (a2*y2);

    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;

    float w0 = (c0 * y0) + (c1 * u1) - (d1 * w1);
    u1 = y0;
    w1 = w0;

    return w0;
}

void ButterworthFilter::reset() {
    x1 = 0;
    x2 = 0;
    y1 = 0;
    y2 = 0;
    u1 = 0;
    w1 = 0;
}

void NotchFilter::configure(float f0, float Q, float sampleRate) {
    const float pi = 3.1415926535f;
    float w0 = 2.0f * pi * f0 / sampleRate;
    float gain = 1.0f / (1.0f + std::tan(w0 / Q / 2.0f));
    b0 = gain;
    b1 = -2.0f * gain * std::cos(w0);
    b2 = gain;
    a1 = b1;
    a2 = 2.0f * gain - 1.0f;
}

float NotchFilter::process(float x0) {
    float y0 = b0*x0 + b1*x1 + b2*x2 - a1*y1 - a2*y2;
    x2 = x1;  x1 = x0;
    y2 = y1;  y1 = y0;
    return y0;
}