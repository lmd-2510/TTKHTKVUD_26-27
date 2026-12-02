"""Evaluate a validation-selected checkpoint and fixed threshold on test people."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from download_data import REPO
from extract_features import load_split
from train_dl import make_model, save_json
from train_rt_multitask import RTMultiTask
from tune_thresholds import write_csv
from visualize import infer, load_selected

DECISION_RULE = "target if target softmax score > threshold; otherwise standard"


def metrics(y, predicted):
    return {
        "macro_f1": float(f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "matrix_rows": "true", "matrix_columns": "predicted", "label_order": ["standard", "target"],
        "samples": len(y), "standard": int((y == 0).sum()), "target": int((y == 1).sum()),
    }


def validate_selection(selected, checkpoint, split, split_hash, checkpoint_hash):
    if selected["split_sha256"] != split_hash or checkpoint["split_sha256"] != split_hash:
        raise ValueError("Selected config, checkpoint and splits.json must have the same hash.")
    if selected["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("Checkpoint bytes differ from the validation-selected checkpoint.")
    if (selected["model"] != checkpoint["model"]
            or checkpoint["model"] not in ("eeg_inception", "eeg_inception_rt_multitask")):
        raise ValueError("Unsupported or mismatched selected model type.")
    threshold = selected["threshold"]
    if (not np.isfinite(threshold) or threshold < np.nextafter(0.0, -np.inf) or threshold > 1
            or selected["decision_rule"] != DECISION_RULE):
        raise ValueError("Invalid fixed threshold or decision rule.")
    fit = checkpoint["fit_participants"]
    validation = checkpoint["validation_participants"]
    if (len(fit) != 30 or len(validation) != 4 or len(split["test"]) != 8
            or len(set(fit + validation)) != 34
            or set(fit + validation) != set(split["train"])
            or set(fit + validation) & set(split["test"])
            or checkpoint["test_participants"] != split["test"]
            or selected["validation_participants"] != validation):
        raise ValueError("Incompatible fit/validation/test participant assignments.")


def method_config(summary, method):
    """Read the checkpoint and threshold already fixed for this validation run."""
    if summary["status"] != "complete":
        raise ValueError("Threshold selection must be complete before test evaluation.")
    run = summary["models"][method]
    return {
        "label": method, "checkpoint": run["checkpoint"], "checkpoint_sha256": run["checkpoint_sha256"],
        "model": run["model"], "threshold": run["best_threshold"],
        "decision_rule": summary["decision_rule"], "split_sha256": summary["split_sha256"],
        "validation_participants": summary["validation_participants"],
        "validation_macro_f1": run["after_threshold"]["macro_f1"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--selected-config", type=Path)
    source.add_argument("--method", choices=["B", "C"],
                        help="Test one method with its frozen threshold from threshold_tuning_combined.")
    parser.add_argument("--splits", type=Path, default=REPO / "configs/splits.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=REPO / "results/metrics/selected_test")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this environment.")
    tuning_dir = REPO / "results/analysis/threshold_tuning_combined"
    if args.method:
        selection_source = tuning_dir / "summary.json"
        selected = method_config(json.loads(selection_source.read_text("utf-8")), args.method)
        args.output_dir = args.output_dir / args.method
    else:
        selection_source = args.selected_config or tuning_dir / "selected_config.json"
        selected = json.loads(selection_source.read_text("utf-8"))
    split = load_split(args.splits)
    split_hash = hashlib.sha256(args.splits.read_bytes()).hexdigest()
    checkpoint_path = Path(selected["checkpoint"])
    if not checkpoint_path.is_absolute():
        checkpoint_path = REPO / checkpoint_path
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    validate_selection(selected, checkpoint, split, split_hash, checkpoint_hash)
    X, y, subjects, names, times = load_selected(split, split["test"])
    if (X.shape[1:] != (16, 129) or names != checkpoint["channel_names"]
            or not np.array_equal(times, checkpoint["times_s"])):
        raise ValueError("Test EEG axes differ from the selected checkpoint.")
    mean = np.asarray(checkpoint["normalization_mean_uv"], dtype=np.float32)
    std = np.asarray(checkpoint["normalization_std_uv"], dtype=np.float32)
    if (mean.shape != (1, len(names), 1) or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("Invalid checkpoint normalization.")
    X = ((X - mean) / std).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite normalized test data.")
    model = make_model("eeg_inception", len(names), len(times))
    if checkpoint["model"] == "eeg_inception_rt_multitask":
        model = RTMultiTask(model)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    probabilities = infer(model, X, args.batch_size, args.device)
    if probabilities.shape != (len(y), 2) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid test model outputs.")
    scores = probabilities[:, 1].astype(np.float64)
    predicted = (scores > selected["threshold"]).astype(np.int64)
    result = metrics(y, predicted)
    per_person = {subject: metrics(y[subjects == subject], predicted[subjects == subject])
                  for subject in split["test"]}
    samples = []
    for subject in split["test"]:
        with np.load(split["participants"][subject]["file"], allow_pickle=False) as data:
            if data["raw_event_samples"].shape != data["y"].shape:
                raise ValueError(f"{subject}: invalid original event samples.")
            samples.extend(data["raw_event_samples"].tolist())
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "predictions.csv",
              ["subject", "raw_event_sample", "true_label", "target_probability", "predicted_label"],
              ([subject, int(sample), int(actual), float(score), int(pred)]
               for subject, sample, actual, score, pred in zip(subjects, samples, y, scores, predicted)))
    saved_config = output / "selected_config.json"
    save_json(saved_config, selected)
    save_json(output / "summary.json", {
        "status": "complete", "scope": "Test evaluation of the validation-selected checkpoint and threshold",
        **result, "selected_config": selected, "test_participants": split["test"],
        "fit_participants": checkpoint["fit_participants"],
        "validation_participants": checkpoint["validation_participants"],
        "validation_macro_f1_after_threshold_selection": selected["validation_macro_f1"],
        "per_participant": per_person,
        "same_checkpoint_argmax_reference": metrics(y, probabilities.argmax(1)),
        "checkpoint_sha256": checkpoint_hash, "split_sha256": split_hash,
        "selected_config_sha256": hashlib.sha256(saved_config.read_bytes()).hexdigest(),
        "selection_source_sha256": hashlib.sha256(selection_source.read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"], "device": args.device, "torch_version": str(torch.__version__),
        "normalization": "Fitting statistics loaded from the selected checkpoint",
        "interpretation": "Model and threshold were selected on validation; test is used for evaluation with those fixed settings.",
    })
    print(f"Selected {selected['label']}; threshold={selected['threshold']:.9f}")
    print(f"TEST macro-F1={result['macro_f1']:.6f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
