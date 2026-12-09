"""One named, stage-explicit metric/export protocol for both test systems.

Classification metrics use global binary counts (online=1), not the mean of
per-day precision/recall. BCE always describes the *raw* neural probability.
No model fitting, threshold selection or dispatch optimization takes place here.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


def binary_metrics(truth, prediction):
    y = np.asarray(truth)
    p = np.asarray(prediction)
    if y.shape != p.shape or not np.isin(y, (0, 1)).all() or not np.isin(p, (0, 1)).all():
        raise ValueError("Truth and prediction must be equally shaped binary arrays")
    y, p = y.astype(bool), p.astype(bool)
    tp, tn = int((y & p).sum()), int((~y & ~p).sum())
    fp, fn = int((~y & p).sum()), int((y & ~p).sum())
    div = lambda a, b: float(a / b) if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "N": int(y.size), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": div(tp + tn, y.size), "Precision": precision,
        "Recall": recall, "F1": div(2 * tp, 2 * tp + fp + fn),
        "OffPrecision": div(tn, tn + fn), "OffRecall": div(tn, tn + fp),
        "OffF1": div(2 * tn, 2 * tn + fp + fn),
        "BalancedAccuracy": 0.5 * (recall + div(tn, tn + fp)),
        "TrueOnlineRate": div(tp + fn, y.size),
        "PredictedOnlineRate": div(tp + fp, y.size),
    }


def raw_probability_bce(truth, probability):
    y, q = np.asarray(truth), np.asarray(probability, dtype=np.float64)
    if y.shape != q.shape or not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError("Probabilities must match truth, be finite, and lie in [0,1]")
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)))


def transition_events(status, initial_status=None):
    u = np.asarray(status, dtype=np.int8)
    if u.ndim != 3:
        raise ValueError("status must have shape [day,generator,hour]")
    if initial_status is None:
        initial = np.zeros(u.shape[:2], dtype=np.int8)
    else:
        initial = np.broadcast_to(np.asarray(initial_status, dtype=np.int8), u.shape[:2])
    delta = np.diff(u, axis=2, prepend=initial[..., None])
    return delta == 1, delta == -1


def event_metrics(truth, prediction, initial_status=None):
    ys, yd = transition_events(truth, initial_status)
    ps, pd = transition_events(prediction, initial_status)
    result = {}
    for label, actual, predicted in (("Startup", ys, ps), ("Shutdown", yd, pd),
                                      ("Event", np.stack((ys, yd)), np.stack((ps, pd)))):
        counts = binary_metrics(actual, predicted)
        for name in ("TP", "FP", "FN", "Precision", "Recall", "F1"):
            result[label + name] = counts[name]
    return result


def majority_template(training_truth, test_days=1):
    """Train-period generator-hour majority; ties online, no test labels used."""
    train = np.asarray(training_truth)
    if train.ndim != 3 or len(train) == 0 or not np.isin(train, (0, 1)).all():
        raise ValueError("training_truth must be nonempty binary [day,generator,hour]")
    template = (train.mean(axis=0) >= 0.5).astype(np.int8)
    return np.repeat(template[None], test_days, axis=0)


def export_predictions(values, days, path):
    """Write Day + hour-major generator columns, matching MATLAB reshape(G,H)."""
    values = np.asarray(values)
    if values.ndim != 3 or len(days) != len(values):
        raise ValueError("values must be [day,generator,hour] with one Day per sample")
    _, generators, hours = values.shape
    columns = [f"Gen{g + 1}_h{h + 1}" for h in range(hours) for g in range(generators)]
    frame = pd.DataFrame(values.transpose(0, 2, 1).reshape(len(values), -1), columns=columns)
    frame.insert(0, "Day", days)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _array_hash(values):
    array = np.ascontiguousarray(values)
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def evaluate_predictions(truth, raw, fixed, prob, days, output_dir, scenario="base",
                         initial_status=None):
    """Evaluate one scenario. Use a distinct output_dir per scenario/run.

    Returns {raw: row, repaired: row}; both rows explicitly identify raw BCE.
    No ED feasibility conclusion is inferred from classification accuracy.
    """
    binary_arrays = [np.asarray(v) for v in (truth, raw, fixed)]
    if any(not np.isin(v, (0, 1)).all() for v in binary_arrays):
        raise ValueError("Truth/raw/repaired must be binary; pass probabilities separately")
    truth, raw, fixed = [v.astype(np.int8) for v in binary_arrays]
    prob = np.asarray(prob, dtype=np.float64)
    if truth.ndim != 3 or len(truth) == 0 or len(days) != len(truth):
        raise ValueError("Expected nonempty [day,generator,hour] arrays and matching days")
    if len(np.unique(days)) != len(days):
        raise ValueError("Day identifiers must be unique within a scenario")
    for arr in (raw, fixed, prob):
        if arr.shape != truth.shape:
            raise ValueError("All arrays must share [day,generator,hour] shape")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    label_hash = _array_hash(truth)
    day_rows, generator_rows, summaries = [], [], []
    for stage, prediction in (("raw", raw), ("repaired", fixed)):
        common = {"Scenario": scenario, "Stage": stage, "Aggregation": "global_binary_counts",
                  "PositiveLabel": 1, "BCEStage": "raw_probability",
                  "InitialEventStatus": "all_off" if initial_status is None else "provided",
                  "LabelArraySHA256": label_hash, "PredictionArraySHA256": _array_hash(prediction)}
        row = {**common, **binary_metrics(truth, prediction),
               **event_metrics(truth, prediction, initial_status),
               "BCE": raw_probability_bce(truth, prob), "Days": len(days)}
        summaries.append(row)
        initial = None if initial_status is None else np.broadcast_to(initial_status, truth.shape[:2])
        for index, day in enumerate(days):
            day_rows.append({"Scenario": scenario, "Stage": stage, "Day": day,
                             **binary_metrics(truth[index], prediction[index]),
                             **event_metrics(truth[index:index + 1], prediction[index:index + 1],
                                             None if initial is None else initial[index:index + 1]),
                             "BCE": raw_probability_bce(truth[index], prob[index]),
                             "BCEStage": "raw_probability"})
        for generator in range(truth.shape[1]):
            generator_rows.append({"Scenario": scenario, "Stage": stage, "Generator": generator + 1,
                                   **binary_metrics(truth[:, generator], prediction[:, generator]),
                                   **event_metrics(truth[:, generator:generator + 1],
                                                   prediction[:, generator:generator + 1],
                                                   None if initial is None else initial[:, generator:generator + 1]),
                                   "BCE": raw_probability_bce(truth[:, generator], prob[:, generator]),
                                   "BCEStage": "raw_probability"})
    validate_metric_rows(pd.DataFrame(summaries))
    pd.DataFrame(summaries).to_csv(directory / "metrics_summary.csv", index=False)
    pd.DataFrame(day_rows).to_csv(directory / "metrics_by_day.csv", index=False)
    pd.DataFrame(generator_rows).to_csv(directory / "generator_metrics.csv", index=False)
    for name, values in (("raw", raw), ("repaired", fixed), ("probability", prob), ("truth", truth)):
        export_predictions(values, days, directory / "predictions" / f"{name}.csv")
    return {row["Stage"]: row for row in summaries}


def validate_metric_rows(frame):
    """Reject wrong field mappings before a summary is used in paper tables."""
    for row in frame.to_dict("records"):
        p, r = float(row["Precision"]), float(row["Recall"])
        expected = 2 * p * r / (p + r) if p + r else 0.0
        if not np.isclose(float(row["F1"]), expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Inconsistent Precision/Recall/F1: {row.get('Scenario')}/{row.get('Stage')}")
        if all(key in row for key in ("TP", "TN", "FP", "FN", "N")):
            n = sum(int(row[k]) for k in ("TP", "TN", "FP", "FN"))
            if n != int(row["N"]) or not np.isclose(row["Accuracy"], (row["TP"] + row["TN"]) / n):
                raise ValueError("Confusion counts do not match N/Accuracy")


def aggregate_scenarios(summary_paths, output_path):
    """Join complete named rows, never positional column arrays or row order."""
    frame = pd.concat([pd.read_csv(path) for path in summary_paths], ignore_index=True)
    required = ["Scenario", "Stage", "Accuracy", "Precision", "Recall", "F1", "BCE", "BCEStage"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing named metric fields: {sorted(missing)}")
    if frame.duplicated(["Scenario", "Stage"]).any():
        raise ValueError("Duplicate Scenario/Stage key; aggregate different seeds separately")
    validate_metric_rows(frame)
    frame = frame.sort_values(["Scenario", "Stage"]).reset_index(drop=True)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
