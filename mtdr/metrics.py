import numpy as np


def binary_metrics(pred, gt):
    if pred.shape != gt.shape:
        raise ValueError("Prediction and GT shapes differ.")
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = pred.size - tp - fp - fn
    n = pred.size
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    return {
        "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "OA": oa,
        "KC": (oa - pe) / (1 - pe) if pe < 1 else None,
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "Recall": tp / (tp + fn) if tp + fn else 0.0,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }


def error_rgb(pred, gt):
    out = np.zeros(pred.shape + (3,), dtype=np.uint8)
    out[pred & gt] = (255, 255, 255)  # True detection
    out[pred & ~gt] = (255, 0, 0)     # False detection
    out[~pred & gt] = (0, 255, 0)     # Missed detection
    return out
