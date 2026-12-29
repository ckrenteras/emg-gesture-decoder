import os
import pandas as pd
import sklearn.metrics as metrics
import numpy as np

from train_offline_models import (
    FEATURE_COLS,
    get_feature_df, apply_baseline_calibration,
    train_lda, evaluate_lda_recalibrated, get_df_features_labels,
)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "my_data", "subject_one", "combined_subject_one.csv")
CLASS_CODE = {"rest": 0, "open_hand": 1, "fist": 2, "three": 5}
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "my_data", "gesture_candidates")


def run_loto(gesture_trials, label, data_dir=DATA_DIR, results_dir=RESULTS_DIR):
    classes = [CLASS_CODE[g] for g in gesture_trials]
    all_trials = sorted(set(t for trials in gesture_trials.values() for t in trials))
    df = pd.read_csv(data_dir)
    feature_df = get_feature_df(df, read_trials=all_trials, classes=classes)
    cal_df = apply_baseline_calibration(feature_df)

    fold_rows = []
    all_true, all_pred = [], []
    for held_out in all_trials:
        train_cal = cal_df[cal_df["trial"] != held_out]
        test_cal = cal_df[cal_df["trial"] == held_out]
        if test_cal.empty:
            continue
        model = train_lda(train_cal, feature_cols=FEATURE_COLS)
        results = evaluate_lda_recalibrated(model, test_cal, feature_cols=FEATURE_COLS)
        fold_rows.append({"held_out_trial": held_out,
                           "score": results["score"], "f1": results["f1"], "bacc": results["bacc"]})
        features, labels = get_df_features_labels(test_cal)
        preds = model.predict(features)
        all_true.extend(labels.tolist())
        all_pred.extend(preds.tolist())

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(results_dir, index=False)

    labels_sorted = sorted(classes)
    cm = metrics.confusion_matrix(all_true, all_pred, labels=labels_sorted)
    np.save(os.join(results_dir, 'confusion_matrices.npy'), cm)



def main():
    # rest/open_hand/pinch use the same set of trials
    rest = list(range(1, 7))
    open_hand = list(range(1, 7))
    fist = list(range(1, 7))
    three = list(range(1, 7))

    run_loto({
        "rest": rest,
        "open_hand": open_hand,
        "fist": fist,
        "three": three
    }, "rest, open_hand, fist, three")

    run_loto({
        "rest": rest,
        "open_hand": open_hand,
        "pinch": pinch,
        "rock_you": list(range(1, 9)) + list(range(17, 21)),
    }, "rest, open_hand(relaxed), pinch, rock_you")


if __name__ == "__main__":
    main()
