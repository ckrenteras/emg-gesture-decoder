#pragma once
#include <vector>
#include "feature_extraction.h"

extern MultiChannelExtractor extractor;

void startSampling();  // starts the 2 kHz ADC timer on the EMG pins
void flushSamples();   // drops any samples buffered but not yet read, restarts windowing
void readAvailableSamples();
