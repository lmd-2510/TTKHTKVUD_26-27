"""Experiment A: select binary decision thresholds using participant validation."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from analyze_model_responses import join_response_times
from download_data import REPO, atomic_output
from extract_features import load_split
from train_dl import make_model, save_json
from train_rt_multitask import RTMultiTask
from train_rt_weighted import evaluate
from visualize import infer, load_selected


def threshold_curve(y, probabilities):
    """Evaluate every distinct validation prediction partition, including ties."""
    y = np.asarray(y)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (y.ndim != 1 or probabilities.shape != y.shape or set(np.unique(y)) != {0, 1}
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or (probabilities > 1).any()):
        raise ValueError("Expected two binary classes and finite target scores in [0,1].")
    # Strict > matches binary argmax at an exactly tied score of 0.5.
    # A threshold just below the minimum includes the all-target partition.
    thresholds = np.unique(np.r_[np.nextafter(probabilities.min(), -np.inf), probabilities, 0.5])
    order = np.argsort(probabilities, kind="stable")
    cumulative_targets = np.r_[0, np.cumsum(y[order], dtype=np.int64)]
    cut = np.searchsorted(probabilities[order], thresholds, side="right")
    fn = cumulative_targets[cut]
    tn = cut - fn
    tp = int(y.sum()) - fn
    fp = int((y == 0).sum()) - tn
    scores = (2 * tn / (2 * tn + fp + fn) + 2 * tp / (2 * tp + fp + fn)) / 2
    best = min(range(len(thresholds)), key=lambda index: (-scores[index], abs(thresholds[index] - .5), thresholds[index]))
    curve = [{"threshold": float(t), "macro_f1": float(score), "tn": int(a), "fp": int(b),
              "fn": int(c), "tp": int(d)} for t, score, a, b, c, d in zip(thresholds, scores, tn, fp, fn, tp)]
    return curve, curve[best]


def write_csv(path, header, rows):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    with atomic_output(path) as stream:
        stream.write(buffer.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=REPO / "configs/splits.json")
    parser.add_argument("--checkpoints", nargs="+", default=[
        "original=results/checkpoints/dl/eeg_inception.pt",
        "B=results/checkpoints/rt_weighting/eeg_inception/slow_1.25.pt",
        "C=results/checkpoints/rt_multitask/eeg_inception/lambda_0.1.pt",
    ], help="Unique LABEL=PATH entries; relative paths resolve from the repo.")
    parser.add_argument("--include-combined", action="store_true",
                        help="Also compare results/checkpoints/rt_combined/eeg_inception/lambda_0.1.pt.")
    parser.add_argument("--timing-dir", type=Path, default=REPO / "results/analysis/response_timing")
    parser.add_argument("--metadata", type=Path, default=REPO / "data/raw/ds004621/task-oddball_eeg.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=REPO / "results/analysis/threshold_tuning")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this environment.")
    if args.include_combined:
        args.checkpoints.append("BC=results/checkpoints/rt_combined/eeg_inception/lambda_0.1.pt")
    checkpoints = {}
    for entry in args.checkpoints:
        label, separator, path = entry.partition("=")
        if not separator or not label or not path or label in checkpoints:
            parser.error("Use unique LABEL=PATH checkpoint entries.")
        checkpoint_path = Path(path)
        if not checkpoint_path.is_absolute():
            checkpoint_path = REPO / checkpoint_path
        checkpoints[label] = (checkpoint_path, torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    split = load_split(args.splits)
    split_hash = hashlib.sha256(args.splits.read_bytes()).hexdigest()
    reference = next(iter(checkpoints.values()))[1]
    fit_people = reference["fit_participants"]
    val_people = reference["validation_participants"]
    if (len(fit_people) != 30 or len(val_people) != 4
            or len(set(fit_people + val_people)) != 34
            or set(fit_people + val_people) != set(split["train"])
            or set(fit_people + val_people) & set(split["test"])):
        raise ValueError("Expected the established 30 fit / 4 validation participant split.")
    for label, (_, checkpoint) in checkpoints.items():
        if (checkpoint["split_sha256"] != split_hash
                or checkpoint["fit_participants"] != fit_people
                or checkpoint["validation_participants"] != val_people
                or checkpoint["test_participants"] != split["test"]):
            raise ValueError(f"{label}: incompatible participant split or hash.")
        if checkpoint["model"] not in ("eeg_inception", "eeg_inception_rt_multitask"):
            raise ValueError(f"{label}: unsupported model type.")
    import json
    timing = json.loads((args.timing_dir / "summary.json").read_text("utf-8"))
    if set(timing["participants"]) != set(split["train"]):
        raise ValueError("Timing inventory must cover the original 34 training participants.")
    metadata = json.loads(args.metadata.read_text("utf-8"))
    # Only validation EEG is loaded. Fitting RT is read to reproduce the existing groups.
    X, y, subjects, names, times = load_selected(split, val_people)
    fit_rt, _ = join_response_times(split, fit_people, args.timing_dir / "trials.csv",
                                     float(metadata["SamplingFrequency"]))
    eligible = fit_rt[np.isfinite(fit_rt)]
    if len(eligible) < 4:
        raise ValueError("Too few eligible fitting RT values.")
    lower, upper = np.percentile(eligible, [25, 75])
    if lower >= upper:
        raise ValueError("Degenerate RT thresholds.")
    rt, samples = join_response_times(split, val_people, args.timing_dir / "trials.csv",
                                     float(metadata["SamplingFrequency"]))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "scope": "Exploratory validation threshold selection, experiment A",
        "split_sha256": split_hash, "fit_participants": fit_people, "validation_participants": val_people,
        "decision_rule": "target if target softmax score > threshold; otherwise standard",
        "selection": "maximum pooled binary validation macro-F1 across distinct score partitions",
        "threshold_tie_break": "closest to 0.5, then smaller threshold",
        "model_tie_break": "first supplied checkpoint label",
        "rt_boundaries_ms": {"fit_target_q25": float(lower), "fit_target_q75": float(upper)},
        "trials_sha256": hashlib.sha256((args.timing_dir / "trials.csv").read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__), "device": args.device, "batch_size": args.batch_size,
    }
    save_json(output / "protocol.json", protocol)
    save_json(output / "summary.json", {**protocol, "status": "running"})
    results, curves, prediction_rows = {}, [], []
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for label, (checkpoint_path, checkpoint) in checkpoints.items():
        if names != checkpoint["channel_names"] or not np.array_equal(times, checkpoint["times_s"]):
            raise ValueError(f"{label}: differing EEG axes.")
        mean = np.asarray(checkpoint["normalization_mean_uv"], dtype=np.float32)
        std = np.asarray(checkpoint["normalization_std_uv"], dtype=np.float32)
        if (mean.shape != (1, len(names), 1) or std.shape != mean.shape
                or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
            raise ValueError(f"{label}: invalid checkpoint normalization.")
        normalized = ((X - mean) / std).astype(np.float32)
        model = make_model("eeg_inception", len(names), len(times))
        if checkpoint["model"] == "eeg_inception_rt_multitask":
            model = RTMultiTask(model)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(args.device)
        probabilities = infer(model, normalized, args.batch_size, args.device)
        original_predicted = probabilities.argmax(1)
        original_score = float(f1_score(y, original_predicted, average="macro", labels=[0, 1], zero_division=0))
        if not np.isclose(original_score, checkpoint["validation_macro_f1"], atol=1e-6, rtol=0):
            raise ValueError(f"{label}: validation macro-F1 does not reproduce the checkpoint.")
        p = probabilities[:, 1].astype(np.float64)
        curve, best = threshold_curve(y, p)
        predicted = (p > best["threshold"]).astype(np.int64)
        before = evaluate(y, original_predicted, subjects, rt, lower, upper)
        after = evaluate(y, predicted, subjects, rt, lower, upper)
        results[label] = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "model": checkpoint["model"], "checkpoint_epoch": checkpoint["epoch"],
            "best_threshold": best["threshold"], "candidate_thresholds": len(curve),
            "before_argmax": before, "after_threshold": after,
            "delta_macro_f1": after["macro_f1"] - before["macro_f1"],
        }
        curves.extend([label, row["threshold"], row["macro_f1"], row["tn"], row["fp"], row["fn"], row["tp"]]
                      for row in curve)
        prediction_rows.extend([label, subject, int(sample), int(actual), float(score), int(old), int(new)]
                               for subject, sample, actual, score, old, new in zip(
                                   subjects, samples, y, p, original_predicted, predicted))
        print(f"{label}: threshold={best['threshold']:.6f}, validation macro-F1 "
              f"{before['macro_f1']:.4f} -> {after['macro_f1']:.4f}", flush=True)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    winner = max(results, key=lambda label: results[label]["after_threshold"]["macro_f1"])
    selected = {
        "label": winner, "checkpoint": results[winner]["checkpoint"],
        "checkpoint_sha256": results[winner]["checkpoint_sha256"],
        "model": results[winner]["model"], "threshold": results[winner]["best_threshold"],
        "decision_rule": protocol["decision_rule"], "split_sha256": split_hash,
        "validation_participants": val_people,
        "validation_macro_f1": results[winner]["after_threshold"]["macro_f1"],
        "normalization": "use the selected checkpoint's fitting mean and standard deviation",
    }
    write_csv(output / "threshold_curves.csv", ["model", "threshold", "macro_f1", "tn", "fp", "fn", "tp"], curves)
    write_csv(output / "predictions.csv", ["model", "subject", "raw_event_sample", "true_label",
                                           "target_probability", "argmax_label", "selected_threshold_label"], prediction_rows)
    save_json(output / "selected_config.json", selected)
    save_json(output / "summary.json", {
        **protocol, "status": "complete", "models": results, "selected_config": selected,
        "interpretation": "Threshold and model selected on previously used validation participants; this score is optimistic and requires confirmation across participant folds and seeds before final test evaluation.",
    })
    print(f"Selected {winner}: threshold={selected['threshold']:.6f}; saved {output}", flush=True)


if __name__ == "__main__":
    main()
