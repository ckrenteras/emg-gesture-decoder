# EMG Gesture Decoder

Real-time hand gesture decoding from two-channels of forearm EMG data, running entirely on a Teensy 4.1 with live predictions streamed wirelessly via WiFI to a local device.

![Demo](docs/media/gesture_decoder_demo.mp4)

TODO: 2–3 sentences on what it does, why you built it, and what makes it interesting.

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

Offline, per-window accuracy on one subject, with per-session recalibration.

| Evaluation | Channels | Balanced accuracy |
|---|---|---|
| Leave-one-trial-out (15 trials) | Both | **92.0% ± 5.2%** |
| Fixed test split (4 trials) | Both | 84.6% |
| Fixed test split (4 trials) | Ch1 only | 82.9% |
| Fixed test split (4 trials) | Ch2 only | 61.6% |

![Confusion matrix](docs/media/emg_confusion_matrix.png)

As shown in the above figure, rest is classified perfectly, offline, by the model, and the open hand and chaka gestures are also identified correctly at almost every occurance (99.5 and 98.4% of occurances, respectively). The "three" gesture is occasionally mistaken for open hand. Fist is misclassified as chaka in 29.2% of cases, in the recorded data, cross-validated, likely because they share the same middle-three-finger-contracted muscle activation.

## How it works

1. **Sampling:** 2 kHz per channel, timer interrupt into a ring buffer
2. **Filtering:** 20–500 Hz Butterworth band, 60 Hz notch
3. **Windowing:** 200 ms windows, updated every 100 ms
4. **Features (10 per channel):** RMS, waveform length, MAV, max and min absolute value, standard deviation, zero crossings, slope sign changes, mean frequency, median frequency
5. **Calibration:** z-score against a rest baseline, then recompute each gesture's centroid
6. **Classification:** LDA on the average of the last 15 windows

## Design decisions

- **Why LDA:** During development, random forest, logistic regression, and LDA models were evaluated as candidate classification models, selected for their published use in EMG decoding and ease of porting to microcontrollers. The LDA model was chosen as it demonstrated the highest performance (cross-validated F1 and balacned accuracy) and because of its potential for real-time, per-session recalibration by recalcuating centroids at the beginning of each seession.
- **Why recalibrate every session:** Session-to-session variance in the EMG data posed a recurring issue to decoder performance, as the amplitude and standard deviations all varied signfiicantly across sessions, even while using the same arm on the same subject. Per-session recalibration greatly improved classification performance, rescaling data so the decoder could learn relative trends between gestures across trials.
- **Why average 15 windows:** The real-time decoder features averaged predictions over multiple windows, in which, for a given gesture, the final prediction is determined by the most frequently predicted gesture over a set number of windows. This presents a trade-off between latency and prediction jitter--fewer windows results in faster prediction but with more noise in predictions, as even a few samples of data can alter predictions. 15 windows were chosen in this project. This corresponds to about 1.5s per prediction and is intended to prevent jitter when moving between gestures, time in which the given gesture is ambiguous in the set of allowable gestures.
- **Matching firmware to Python:** TODO (how you tested it, and the current error)

## Hardware

| Part | Purpose |
|---|---|
| Teensy 4.1 | Sampling and inference |
| MyoWare 2.0 Muscle Sensor x2 | Signal acquisition |
| MyoWare 2.0 Cable Shield x2 | Signal acquisition (connect sensor to EMG pads) |
| MyoWare 2.0 Power Shield x2 | Power EMG sensors |
| Electrode Pad Sensor Cable 3 Connector x2 | Connect sensor to reference and bipolar EMG pads |
| Adafruit AirLift – ESP32 WiFi Co-Processor Breakout Board | WiFi access point |
| ESP32-C3 | Servo hand (in progress) |
| MG90S 9G Micro Servo Motor | Servo hand movement (in-progress) |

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

## Next steps

- [ ] Build servo hand and validate client firmware
- [ ] Measure live accuracy and latency
- [ ] Test on more subjects

## Acknowledgments

- Early models used data from Toro-Ossaba et al., 2022 (1).
- Sliding windowing and normalization inspired by Wahid et al., 2020 (3) and Tanaka et al., 2022 (2).
- Pre-processing inspired by Tanaka et al., 2022 (2), Li et al., 2014 (5), and Toro-Ossaba et al., 2022 (1).
- EMG placement inspired by Qiu et al., 2025 (4).


## References 
[1] A. Toro-Ossaba, J. Jaramillo-Tigreros, J. C. Tejada, A. Peña, A. López-González, and R. A. Castanho, “LSTM Recurrent Neural Network for Hand Gesture Recognition Using EMG Signals,” Applied Sciences, vol. 12, no. 19, p. 9700, Jan. 2022, doi: 10.3390/app12199700.

[2] T. Tanaka, I. Nambu, Y. Maruyama, and Y. Wada, “Sliding-Window Normalization to Improve the Performance of Machine-Learning Models for Real-Time Motion Prediction Using Electromyography,” May 19, 2022. doi: 10.3390/s22135005.

[3] M. F. Wahid, R. Tafreshi, and R. Langari, “A Multi-Window Majority Voting Strategy to Improve Hand Gesture Recognition Accuracies Using Electromyography Signal,” IEEE Transactions on Neural Systems and Rehabilitation Engineering, vol. 28, no. 2, pp. 427–436, Feb. 2020, doi: 10.1109/tnsre.2019.2961706.

[4] F. Qiu, X. Liu, and X. Ye, “Influence of Electrode Placement on the Recognition of Different Gesture Categories Using High-Density sEMG,” Frontiers in Neuroscience, vol. 19, Dec. 2025, doi: 10.3389/fnins.2025.1750792.

[5] X. Li, Y. Wang, and J. Yang, “Design and Implementation of Cascade IIR Notch Filters for Narrow-Band Interferences Suppression,” JOURNAL OF ELECTRONIC MEASUREMENT AND INSTRUMENT, vol. 27, no. 6, pp. 492–497, Feb. 2014, doi: 10.3724/sp.j.1187.2013.00492.