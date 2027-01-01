"""Plot filtered EMG signal across a whole trial, colored by class, to visually
compare 'clean' trials against trials suspected of having a bad rest baseline.
One row per trial, one column per channel.
Usage:
    python plot_trial_signals.py --trials 3 9
    python plot_trial_signals.py --trials 1 3 6 7 9 --out ../../results/my-data/two-channel/trial_signals.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'training'))
from train_offline_models import (
    DATA_PATH, CLASS_MAPPING, WINDOW, RAW_COLS, CHANNELS,
    adc_to_volts, filter_emg, LOW_PASS_FREQ, HIGH_PASS_FREQ, SAMPLE_RATE,
)

# rest, open_hand, pinch, shaka (must use the same ids as CLASS_MAPPING)
CLASS_COLORS = {0: "#dddddd", 1: "#a6cee3", 2: "#b2df8a", 5: "#fb9a99", 6: "#231165"}


def build_trial_signal(df, trial):
    trial_df = df[df["trial"] == trial].reset_index(drop=True).copy()
    for raw, ch in zip(RAW_COLS, CHANNELS):
        trial_df[ch] = adc_to_volts(trial_df[raw])
    low_passed = filter_emg(trial_df, cutoff=LOW_PASS_FREQ, fs=SAMPLE_RATE, filter_type="lowpass")
    filtered = filter_emg(low_passed, cutoff=HIGH_PASS_FREQ, fs=SAMPLE_RATE, filter_type="highpass")
    for ch in CHANNELS:
        filtered[f"{ch}_rms_envelope"] = (
            filtered[ch].pow(2).rolling(window=WINDOW, step=1, min_periods=WINDOW).mean().pow(0.5)
        ).bfill()
    # NOTE: 'time_ms'/'sample' reset to 0 at the start of every class segment
    # within a trial, so they can't be used as a continuous x-axis here.
    # Row order within a trial is chronological, so build time from that instead.
    filtered["t_sec"] = np.arange(len(filtered)) / SAMPLE_RATE

    # drop the filter warm-up transient (sosfilt starts from zero initial state,
    # producing a large spike at t=0 that swamps the y-scale otherwise)
    settle_samples = int(0.5 * SAMPLE_RATE)
    filtered = filtered.iloc[settle_samples:].reset_index(drop=True)
    return filtered


def plot_trials(df, trials, out_path):
    fig, axes = plt.subplots(len(trials), len(CHANNELS),
                             figsize=(7 * len(CHANNELS), 3 * len(trials)), squeeze=False)

    for row, trial in enumerate(trials):
        sig = build_trial_signal(df, trial)

        for col, ch in enumerate(CHANNELS):
            ax = axes[row][col]
            for _, block in sig.groupby((sig["class"] != sig["class"].shift()).cumsum()):
                cls_val = block["class"].iloc[0]
                ax.axvspan(block["t_sec"].iloc[0], block["t_sec"].iloc[-1],
                           color=CLASS_COLORS.get(cls_val, "#ffffff"), alpha=0.5, lw=0)

            ax.plot(sig["t_sec"], sig[ch], color="#333333", linewidth=0.3, alpha=0.7)
            ax.plot(sig["t_sec"], sig[f"{ch}_rms_envelope"], color="black", linewidth=1.2)

            rest_rms = sig.loc[sig["class"] == 0, f"{ch}_rms_envelope"].mean()
            ax.axhline(rest_rms, color="red", linestyle="--", linewidth=1,
                       label=f"mean rest RMS = {rest_rms:.4f}")

            y_lim = np.percentile(np.abs(sig[ch]), 99.9) * 1.3
            ax.set_ylim(-y_lim, y_lim)

            ax.set_title(f"Trial {trial}, {ch}")
            ax.set_ylabel("filtered EMG (V)")
            ax.legend(loc="upper right", fontsize=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.5) for c in CLASS_COLORS.values()]
    labels = [CLASS_MAPPING[k] for k in CLASS_COLORS]
    fig.legend(handles, labels, loc="upper center", ncol=len(CLASS_COLORS), bbox_to_anchor=(0.5, 1.02))
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, nargs="+", default=[10, 14])
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--out", default=os.path.join("..", "..", "results", "my-data", "two-channel", "trial_signal_comparison.png"))
    args = parser.parse_args()

    df = pd.read_csv(args.data_path)
    plot_trials(df, args.trials, args.out)


if __name__ == "__main__":
    main()
