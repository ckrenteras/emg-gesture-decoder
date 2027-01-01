# EMG Gesture Decoder

Real-time hand gesture decoding from two channels of forearm EMG, running entirely on a Teensy 4.1, with live predictions streamed over WiFi.

![Demo](docs/media/gesture_decoder_demo.gif)

This project infers hand gestures from forearm muscle activity alone, with no camera or motion sensors. EMG is filtered, normalized with a short per-session calibration, and classified on-device by an LDA model. The next step is a 3D-printed servo hand that mirrors the decoded gesture, as a simplified model of a prosthetic hand.

![Demo](docs/media/gesture_decoder_demo.mp4)

This project implements a real-time hand gesture decoder using two channels of EMG data from the user's forearm--inferring hand gestures from a defined set without direct knowledge of hand positioning or muscle activation. EMG data is pre-processed using butterworth and notch filtering and is normalized using per-session calibration before being decoded using an LDA model ported to Teensy 4.1. Future work will integrate remote WiFi connection to stream results to a 3D printed, model hand, controlled by Servos with an ESP32-C3, serving as a simplified model prosthetic hand.

**Gestures:** rest, open hand, fist, three, chaka

## System overview

```mermaid
flowchart LR
    A[EMG electrodes x2] --> B[Teensy 4.1<br/>sample, filter, extract features, LDA]
    B -->|WiFi / UDP| C[Laptop display]
    B -->|WiFi / UDP| D[ESP32-C3 servo hand<br/>in progress]
```

## Results

Offline, per-window accuracy on one subject. In each held-out trial, the first 40 windows (~4 s) of each gesture are used for recalibration and excluded from scoring.

| Evaluation | Channels | Balanced accuracy |
|---|---|---|
| Leave-one-trial-out (15 trials) | Both | **92.0% ± 5.2%** |
| Fixed test split (4 trials) | Both | 84.6% |
| Fixed test split (4 trials) | Ch1 only | 82.9% |
| Fixed test split (4 trials) | Ch2 only | 61.6% |

*Leave-one-trial-out confusion matrix, pooled over 15 trials.*

![Confusion matrix](docs/media/emg_confusion_matrix.png)

Rest, open hand, and chaka are identified almost perfectly (100%, 99.5%, and 98.4%). Fist is the weak point: 29.2% of fist windows are classified as chaka, likely because both gestures curl the middle three fingers. Three is mistaken for open hand in 6.0% of windows. The fixed split scores lower because it includes the three hardest trials (7, 10, and 13).

## How it works

1. **Sampling:** 2 kHz per channel, timer interrupt into a ring buffer
2. **Filtering:** 20–500 Hz Butterworth band, 60 Hz notch
3. **Windowing:** 200 ms windows, updated every 100 ms
4. **Features (10 per channel):** RMS, waveform length, MAV, max and min absolute value, standard deviation, zero crossings, slope sign changes, mean frequency, median frequency
5. **Calibration:** z-score against a rest baseline, then recompute each gesture's centroid
6. **Classification:** LDA on the average of the last 15 windows

## Design decisions

- **Why LDA:** I compared LDA, logistic regression, and random forest on an earlier single-channel, four-gesture dataset. LDA with per-session recalibration scored highest (85% balanced accuracy vs. 79% for the other two, which were not recalibrated). It is also simple to port, and its centroids can be recomputed in seconds at the start of a session.
- **Why recalibrate every session:** EMG amplitude and variance shifted significantly between sessions, even on the same arm. On the same dataset, recomputing centroids for each trial raised balanced accuracy from 76% to 86% on the same held-out trials.
- **Why average 15 windows:** Single-window predictions jitter, especially between gestures. The firmware averages calibrated features over the last 15 windows (1.6 s of signal) and updates every 100 ms. Fewer windows respond faster but are less stable.
- **Matching firmware to Python:** The firmware reproduces the pandas/NumPy pipeline, including window alignment and zero crossings at window edges. It uses a direct 400-point DFT because the ARM FFT library only accepts power-of-2 lengths, and zero-padding would shift the frequency bins.

## Hardware

| Part | Purpose |
|---|---|
| Teensy 4.1 | Sampling and inference |
| MyoWare 2.0 Muscle Sensor x2 | Signal acquisition (RAW envelope used) |
| MyoWare 2.0 Cable Shield x2 | Signal acquisition (connect sensor to EMG pads) |
| MyoWare 2.0 Power Shield x2 | Power EMG sensors |
| Electrode Pad Sensor Cable 3 Connector x2 | Connect sensor to reference and bipolar EMG pads |
| Adafruit AirLift – ESP32 WiFi Co-Processor Breakout Board | WiFi access point |
| ESP32-C3 | Servo hand (in progress) |
| MG90S 9G Micro Servo Motor x5 | Servo hand movement (in-progress) |

| Teensy pin | Connection |
|---|---|
| A0 (14) | EMG channel 1, posterior forearm |
| A1 (15) | EMG channel 2, anterior forearm |
| 10 / 9 / 8 | WiFi module CS / BUSY / RESET |
| TODO | WiFi module SPI and power |

![Electrode placement](docs/images/electrodes.jpg)
<!-- TODO: add electrode placement photo -->

> **Safety:** Run from battery power while wearing the electrodes. Do not connect the circuit to anything plugged into the wall.

## Setup

Requires [PlatformIO](https://platformio.org/) and Python 3.10+.

```bash
git clone https://github.com/ckrenteras/emg-gesture-decoder.git
cd emg-gesture-decoder
pip install -r requirements.txt
```

Create `firmware/include/secrets.h` with a password of at least 8 characters:

```cpp
#define AP_PASSWORD "[your-password]"
```

## Usage

### Run the trained model

1. Flash the Teensy: `pio run -e host -t upload`
2. Connect your laptop to the `emg_wifi` network.
3. Start the display: `python python/realtime/display_receiver.py`
4. Follow the prompts to calibrate rest and then each gesture (about 40 seconds).

The included model was trained on one person, so accuracy for other users is untested.

### Train on your own data

Recordings are not included in this repo.

1. Flash the recording firmware: `pio run -e collect -t upload`
2. Set the serial port, gesture, class and trial in `python/realtime/logger.py`, then run it once per recording.
3. Merge the recordings:
```bash
python python/analysis/combine_datafiles.py
```

4. Set the trials in `python/training/train_offline_models.py`, then train, evaluate and export:

```bash
python python/training/train_offline_models.py
python python/training/loto_cv.py
python python/training/export_model_header.py
```

5. Flash the updated model: `pio run -e host -t upload`

## Wireless servo hand (in progress)

An ESP32-C3 joins the Teensy's WiFi network, receives gesture predictions over UDP, and drives five servos (one per finger) to mirror the decoded gesture. If it stops hearing from the Teensy for at least 3 seconds, the hand returns to rest.

**Status:** firmware written; not yet tested on hardware.

- [x] Client firmware
- [ ] 3D print and assemble the hand
- [ ] Calibrate servo range and finger positions
- [ ] Test end to end with live predictions

## Repository layout

```
firmware/src/host/      Decoder and WiFi access point (Teensy)
firmware/src/collect/   Raw EMG streaming for recording (Teensy)
firmware/src/client/    Servo hand (ESP32-C3)
firmware/lib/protocol/  Shared UDP packet format
python/realtime/        Data logger and live display
python/training/        Training, evaluation and model export
python/analysis/        Data merging and plots
models/                 Trained models (v5 is current)
results/                Current evaluation results
```

## Limitations

- Trained and tested on one subject
- Accuracy is measured offline, not during live use
- Offline normalization uses all of a held-out trial's rest data, so scores may be slightly optimistic
- End-to-end latency has not been measured
- Real time prediciton jitter still occurs when moving between gestures, and hand gestures and ambiguous given the set of known gestures
- A larger set of 8 hand gestures was initially evaluated, including index point, peace sign, and rock on gestures. The subset of 5 chosen gestures in this project were selected as they were identifiable with reasonable accuracy by the pipeline.

## Next steps

- [ ] Build servo hand and validate client firmware
- [ ] Measure live accuracy and latency
- [ ] Test on more subjects

## Acknowledgments

- Early models used data from [1].
- Sliding windowing and normalization inspired by [3] and [2].
- Pre-processing inspired by [2], [5], and [1].
- EMG placement inspired by [4].


## References 
[1] A. Toro-Ossaba, J. Jaramillo-Tigreros, J. C. Tejada, A. Peña, A. López-González, and R. A. Castanho, “LSTM Recurrent Neural Network for Hand Gesture Recognition Using EMG Signals,” Applied Sciences, vol. 12, no. 19, p. 9700, Sept. 2022, doi: 10.3390/app12199700.

[2] T. Tanaka, I. Nambu, Y. Maruyama, and Y. Wada, “Sliding-Window Normalization to Improve the Performance of Machine-Learning Models for Real-Time Motion Prediction Using Electromyography,” Sensors 22(13), 5005, July, 2022. doi: 10.3390/s22135005.

[3] M. F. Wahid, R. Tafreshi, and R. Langari, “A Multi-Window Majority Voting Strategy to Improve Hand Gesture Recognition Accuracies Using Electromyography Signal,” IEEE Transactions on Neural Systems and Rehabilitation Engineering, vol. 28, no. 2, pp. 427–436, Feb. 2020, doi: 10.1109/tnsre.2019.2961706.

[4] F. Qiu, X. Liu, and X. Ye, “Influence of Electrode Placement on the Recognition of Different Gesture Categories Using High-Density sEMG,” Frontiers in Neuroscience, vol. 19, Dec. 2025, doi: 10.3389/fnins.2025.1750792.

[5] X. Li, Y. Wang, and J. Yang, “Design and Implementation of Cascade IIR Notch Filters for Narrow-Band Interferences Suppression,” Journal of Electronic Measurement AND Instrument, vol. 27, no. 6, pp. 492–497, Feb. 2013, doi: 10.3724/sp.j.1187.2013.00492.