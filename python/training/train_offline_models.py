import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from scipy.signal import butter, sosfilt, iirnotch, tf2sos
from scipy.stats import median_abs_deviation
import sklearn.metrics as metrics
import json
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = csv_path = os.path.join(PROJECT_ROOT, "data", 'my-data', 'subject_one', "combined_subject_one_2ch.csv")
RESULTS_PATH = os.path.join(PROJECT_ROOT, 'results', 'my-data', 'two-channel')
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "v5")

# ======= pre processing consts =====
LOW_PASS_FREQ = 500
HIGH_PASS_FREQ = 20
SAMPLE_RATE = 2000 # Hz
WINDOW = 400
STEP = 200
WAMP_THRESHOLD = 0.003


# ====== dataset consts =======
TRIALS = range(1, 16)
CLASSES = [0, 1, 2, 5, 6] # rest, open_hand, fist, three, shaka
BITS = 10
VREF = 3.7

#=======  model constants =======
RAW_COLS = ['adc1', 'adc2']
CHANNELS = ['ch1', 'ch2']

BASE_FEATURES = ["RMS", "waveform_len", "MAV", "max_abs", "min_abs", "std",
                 "zero_crossings", "mean_freq", "median_freq", "ssc"]
FEATURE_COLS = [f"{ch}_{f}" for ch in CHANNELS for f in BASE_FEATURES]
CALIBRATION_Z_CLIP = 500
CLASS_MAPPING = {
    0: "rest",
    1: "open_hand",
    2: "fist",
    5: "three",
    6: "shaka"
}

# ====== training consts ===========
TEST_TRIALS = [2, 7, 10, 13] 
RECAL_CALIBRATION_WINDOWS = 40 #~4s

#======== pre processing ============

def butterworth_filter(data, order=3, cutoff=HIGH_PASS_FREQ, fs=SAMPLE_RATE, filter_type='highpass'):
    if filter_type not in ['lowpass', 'highpass', 'bandpass', 'bandstop']:
        raise ValueError("Invalid filter type requested")
    sos = butter(N=order, Wn=cutoff, fs=SAMPLE_RATE, btype=filter_type, output='sos')
    filtered_data = sosfilt(sos, data)
    return filtered_data

def notch_filter(data, f0=60, Q=30, fs=SAMPLE_RATE):
    sos_notch = tf2sos(*iirnotch(f0, Q, fs))
    return sosfilt(sos_notch, data)
    
def filter_emg(df, channels=CHANNELS, cutoff=HIGH_PASS_FREQ, fs=SAMPLE_RATE,
               butter_order=3, filter_type='highpass'):
    df = df.copy()
    for ch in channels:
        df[ch] = df.groupby('trial')[ch].transform(
            lambda s: butterworth_filter(s.to_numpy(), order=butter_order, cutoff=cutoff,
                                         fs=fs, filter_type=filter_type))
    return df

def notch_emg(df, channels=CHANNELS, f0=60, Q=30, fs=SAMPLE_RATE):
    df = df.copy()
    for ch in channels:
        df[ch] = df.groupby('trial')[ch].transform(
            lambda s: notch_filter(s.to_numpy(), f0=f0, Q=Q, fs=fs))
    return df
# ===== feature extraction =========

def channel_cols(ch):
    """one channel's feature columns"""
    return [f"{ch}_{f}" for f in BASE_FEATURES]

def adc_to_volts(adc, vref=VREF, bits=BITS):
     return (adc * vref) / (2 ** bits - 1)

freqs = np.fft.rfftfreq(WINDOW, d=1/SAMPLE_RATE)

def channel_features(s, prefix):
    """window features for one filtered channel"""
    roll = s.rolling(window=WINDOW, step=STEP)

    def mean_freq(x):
        power = np.abs(np.fft.rfft(x)) ** 2
        return np.sum(freqs * power) / np.sum(power)
    def median_freq(x):
        power = np.abs(np.fft.rfft(x)) ** 2
        cum_power = np.cumsum(power)
        return freqs[np.searchsorted(cum_power, cum_power[-1] / 2)]
    def ssc(x):
        diffs = np.diff(x)
        return np.sum(diffs[:-1] * diffs[1:] < 0)
    def wamp(x, threshold=WAMP_THRESHOLD):
        return np.sum(np.abs(np.diff(x)) > threshold)

    return pd.DataFrame({
        f"{prefix}_RMS": s.pow(2).rolling(window=WINDOW, step=STEP).mean().pow(0.5),
        f"{prefix}_waveform_len": roll.apply(lambda x: np.abs(np.diff(x)).sum(), raw=True),
        f"{prefix}_MAV": roll.apply(lambda x: np.abs(x).mean(), raw=True),
        f"{prefix}_max_abs": roll.apply(lambda x: np.abs(x).max(), raw=True),
        f"{prefix}_min_abs": roll.apply(lambda x: np.abs(x).min(), raw=True),
        f"{prefix}_std": roll.std(),
        f"{prefix}_zero_crossings": (s.shift(1) * s < 0).rolling(window=WINDOW, step=STEP).sum(),
        f"{prefix}_mean_freq": roll.apply(mean_freq, raw=True),
        f"{prefix}_median_freq": roll.apply(median_freq, raw=True),
        f"{prefix}_ssc": roll.apply(ssc, raw=True),
        f"{prefix}_wamp": roll.apply(wamp, raw=True),
    })


def get_feature_df(df, read_trials=range(1, 9), classes=range(0, 5), filter=True,
                   order=3, fs=SAMPLE_RATE, hpf=HIGH_PASS_FREQ, lpf=LOW_PASS_FREQ,
                   notch_f=60, notch_Q=30):
    df = df.copy()
    for raw, ch in zip(RAW_COLS, CHANNELS):
        df[ch] = adc_to_volts(df[raw])
    if filter:
        df = filter_emg(df, cutoff=lpf, fs=fs, butter_order=order, filter_type='lowpass')
        df = filter_emg(df, cutoff=hpf, fs=fs, butter_order=order, filter_type='highpass')
        df = notch_emg(df, f0=notch_f, Q=notch_Q, fs=fs)
    df = df[df['trial'].isin(read_trials)] # if ignoring select trials or classes
    df = df[df['class'].isin(classes)]

    # labels and masks are shared by every channel, computed once
    rolling_class = df["class"].rolling(window=WINDOW, step=STEP)
    rolling_trial = df["trial"].rolling(window=WINDOW, step=STEP)
    meta_df = pd.DataFrame({
        "class": df["class"].rolling(window=WINDOW, step=STEP).apply(lambda w: w.iloc[0]),
        "subject": df["subject"].rolling(window=WINDOW, step=STEP).apply(lambda w: w.iloc[0]),
        "trial": df["trial"].rolling(window=WINDOW, step=STEP).apply(lambda w: w.iloc[0]),
        "mask_mixed_col": rolling_class.min() == rolling_class.max(),
        "mask_mixed_trial": rolling_trial.min() == rolling_trial.max(),
    })

    feature_df = pd.concat([channel_features(df[ch], ch) for ch in CHANNELS] + [meta_df], axis=1)
    feature_df = feature_df[feature_df['mask_mixed_col']] # applies filters from lines 129/130 to avoid mixed trials
                                                          # /mixed class windows
    feature_df = feature_df[feature_df['mask_mixed_trial']]

    # drop each trial's first window: the Butterworth filter starts from zero,
    # so that window is the filter's startup transient
    feature_df = feature_df[feature_df.groupby('trial').cumcount() != 0]
    return feature_df

def get_train_test_df(data_path=DATA_PATH, train_trials=range(1, 9), 
                      test_trials=range(9, 11), classes=range(0, 5)):
    for trial in test_trials:
        if trial in train_trials:
            raise ValueError("WARNING: Data leakage. Overlapping trials in test and train split")
        if trial > max(TRIALS) or trial < 1:
            raise ValueError("Ivalid test trial requested")
    for trial in train_trials:
        if trial > max(TRIALS) or trial < 1:
            raise ValueError("Ivalid train trial requested")
    
    df = pd.read_csv(data_path)
    train_df = get_feature_df(df, read_trials=train_trials, classes=classes)
    test_df = get_feature_df(df, read_trials=test_trials, classes=classes)
    return train_df, test_df

# ============== baseline calibration ============

def get_subject_rest_stats(feature_df, amplitude_cols, rest_class=0, max_samples=10000):
    rest_df = feature_df[feature_df['class'] == rest_class]
    if max_samples is not None:
        rest_df = rest_df.groupby('trial', group_keys=False).head(max_samples)
    rest_median = rest_df.groupby('trial')[amplitude_cols].median()
    rest_mad = rest_df.groupby('trial')[amplitude_cols].agg(
        lambda s: median_abs_deviation(s, scale='normal', nan_policy='omit')
    )
    return rest_median, rest_mad

def apply_baseline_calibration(feature_df, amplitude_cols=FEATURE_COLS, rest_class=0,
                               max_samples=5000, eps=1e-8, clip=CALIBRATION_Z_CLIP):
    rest_median, rest_mad = get_subject_rest_stats(feature_df, amplitude_cols, rest_class=rest_class, max_samples=max_samples)
    calibrated_df = feature_df.copy()
    for trial in rest_median.index:
        mask = calibrated_df['trial'] == trial
        z = (
            (calibrated_df.loc[mask, amplitude_cols] - rest_median.loc[trial])
            / (rest_mad.loc[trial] + eps)
        )
        calibrated_df.loc[mask, amplitude_cols] = z.clip(-clip, clip)
    return calibrated_df

# ======== train + eval ===============

def get_df_features_labels(df, feature_cols=FEATURE_COLS):
    features = df[feature_cols].to_numpy()
    labels = df["class"].to_numpy()
    return features, labels

def train_lda(df, feature_cols=FEATURE_COLS, store_covariance=True):
    features, labels = get_df_features_labels(df, feature_cols)
    lda = LinearDiscriminantAnalysis(store_covariance=store_covariance)
    lda.fit(features, labels)
    return lda

def lda_discriminant_scores(features, centroids, cov_inv, priors, classes):
    """from scratch implementation of lda disc. f'n so we can dynamically adjust centroids
    per trials"""
    scores = np.zeros((len(features), len(classes)))
    for i, c in enumerate(classes):
        mu = centroids[c]
        w = cov_inv @ mu
        b = -0.5 * mu.T @ cov_inv @ mu + np.log(priors[i])
        scores[:, i] = features @ w + b
    return scores

def evaluate_lda_recalibrated(model, df, feature_cols=FEATURE_COLS,
                              classes=CLASSES, calibration_windows=RECAL_CALIBRATION_WINDOWS):
    
    cov_inv = np.linalg.pinv(model.covariance_)
    priors = model.priors_
    classes_sorted = sorted(classes)
    all_true, all_pred = [], []
    skipped = []
    for trial, trial_df in df.groupby('trial'):
        centroids = {}
        eval_idx_parts = []
        for c in classes_sorted:
            class_rows = trial_df[trial_df['class'] == c]
            if len(class_rows) <= calibration_windows:
                print(f"skipping class {c} in trial {trial}")
                skipped.append(trial)
                centroids = None
                break
            centroids[c] = class_rows.iloc[:calibration_windows][feature_cols].mean(axis=0).to_numpy()
            eval_idx_parts.append(class_rows.index[calibration_windows:])
        if centroids is None:
            continue
        eval_rows = trial_df.loc[np.concatenate(eval_idx_parts)]
        features = eval_rows[feature_cols].to_numpy()
        scores = lda_discriminant_scores(features, centroids, cov_inv, priors, classes_sorted)
        preds = np.array(classes_sorted)[np.argmax(scores, axis=1)]
        all_true.extend(eval_rows['class'].tolist())
        all_pred.extend(preds.tolist())

    if skipped:
        print(f"WARNING: skipped trials with too few windows to recalibrate: {sorted(set(skipped))}")

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    results = {
        'preds': all_pred,
        'score': float((all_true == all_pred).mean()),
        'f1': metrics.f1_score(all_true, all_pred, average='macro'),
        'bacc': metrics.balanced_accuracy_score(all_true, all_pred),
        'confusion_matrix': metrics.confusion_matrix(all_true, all_pred, labels=classes_sorted)
    }
    return results
# =========== save results =============

def save_performance_metrics(train_results, test_results, classes, classifier_type='log_reg', results_dir=RESULTS_PATH):
    os.makedirs(results_dir, exist_ok=True)
    tag = ""
    for c in classes:
        tag += str(c)
    train_clean = train_results.copy()
    test_clean = test_results.copy()
    del train_clean['preds']
    del test_clean['preds']
    train_confusion_matrix = train_clean.pop('confusion_matrix', None)
    test_confusion_matrix = test_clean.pop('confusion_matrix', None)
 
    train_confusion_path = os.path.join(results_dir, classifier_type + '_train_confusion_matrix_' + tag + '.npy')
    test_confusion_path = os.path.join(results_dir, classifier_type + '_test_confusion_matrix_' + tag + '.npy')
    results_path = os.path.join(results_dir, classifier_type + f'_sumary_results_{tag}.csv')
    np.save(train_confusion_path, train_confusion_matrix)
    np.save(test_confusion_path, test_confusion_matrix)

    results = [train_clean, test_clean]
    results_df = pd.DataFrame(results, index=['train', 'test'])

    results_df.to_csv(results_path, index=True, index_label='split')

# ========= runner ========

def main():
    os.makedirs(MODEL_PATH, exist_ok=True)

    train_trials = [t for t in TRIALS if t not in TEST_TRIALS]
    train_feature, test_feature = get_train_test_df(data_path=DATA_PATH,
                                                    train_trials=train_trials,
                                                    test_trials=TEST_TRIALS,
                                                    classes=CLASSES)
    train_cal = apply_baseline_calibration(train_feature)
    test_cal = apply_baseline_calibration(test_feature)

    # ablation: does the second channel help?
    for name, cols in {"ch1": channel_cols("ch1"),
                       "ch2": channel_cols("ch2"),
                       "both": FEATURE_COLS}.items():
        lda = train_lda(train_cal, feature_cols=cols)
        train_res = evaluate_lda_recalibrated(lda, train_cal, feature_cols=cols)
        test_res = evaluate_lda_recalibrated(lda, test_cal, feature_cols=cols)
        save_performance_metrics(train_res, test_res, CLASSES, classifier_type=f"lda_recal_{name}")
        print(f"{name}: test bacc {test_res['bacc']:.3f}")

    # the deployed model uses both channels
    lda = train_lda(train_cal, feature_cols=FEATURE_COLS)
    np.save(os.path.join(MODEL_PATH, "lda_shared_covariance.npy"), lda.covariance_)
    with open(os.path.join(MODEL_PATH, "train_centroids.json"), "w") as f:
        json.dump(lda.means_.tolist(), f)
    with open(os.path.join(MODEL_PATH, "class_priors.json"), "w") as f:
        json.dump(lda.priors_.tolist(), f)
    with open(os.path.join(MODEL_PATH, "feature_columns.json"), "w") as f:
        json.dump(FEATURE_COLS, f)
    with open(os.path.join(MODEL_PATH, "class_mapping.json"), "w") as f:
        json.dump({str(k): v for k, v in CLASS_MAPPING.items()}, f)

if __name__ == "__main__":
    main()