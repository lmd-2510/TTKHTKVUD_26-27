"""Compare slow-target loss weighting with a paired DL control on validation people."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, f1_score

from analyze_model_responses import join_response_times, reaction_groups
from download_data import REPO, atomic_output
from extract_features import load_split
from train_dl import loader, make_model, predict, save_json
from visualize import load_selected


def rt_weights(y, rt, upper, multiplier):
    """Redistribute target loss mass, including targets without eligible responses."""
    weights = np.ones(len(y), dtype=np.float32)
    target = y == 1
    slow = target & np.isfinite(rt) & (rt > upper)
    weights[slow] = multiplier
    weights[target] /= weights[target].mean()
    return weights


def weighted_loss(logits, labels, sample_weights, class_weights):
    # The denominator matches the original weighted CrossEntropyLoss when all
    # sample weights are one. Target weights have mean one over the fit set.
    losses = nn.functional.cross_entropy(logits, labels, weight=class_weights, reduction="none")
    return (losses * sample_weights).sum() / class_weights[labels].sum()


def evaluate(y, predicted, subjects, rt, lower, upper):
    groups = reaction_groups(rt, lower, upper)
    target_groups = {}
    for group in ("fast", "middle", "slow", "no_eligible_response"):
        mask = (y == 1) & (groups == group)
        count = int(mask.sum())
        correct = int((predicted[mask] == 1).sum())
        target_groups[group] = {"targets": count, "correct": correct,
                                "target_recall": correct / count if count else None}
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    per_person = {}
    for subject in sorted(set(subjects)):
        mask = subjects == subject
        person_matrix = confusion_matrix(y[mask], predicted[mask], labels=[0, 1])
        per_person[subject] = {
            "macro_f1": float(f1_score(y[mask], predicted[mask], average="macro", labels=[0, 1], zero_division=0)),
            "confusion_matrix": person_matrix.tolist(),
            "target_recall": float(person_matrix[1, 1] / person_matrix[1].sum()),
            "target_groups": {},
        }
        for group in target_groups:
            selected = mask & (y == 1) & (groups == group)
            count = int(selected.sum())
            correct = int((predicted[selected] == 1).sum())
            per_person[subject]["target_groups"][group] = {
                "targets": count, "correct": correct,
                "target_recall": correct / count if count else None,
            }
    return {"macro_f1": float(f1_score(y, predicted, average="macro", labels=[0, 1], zero_division=0)),
            "confusion_matrix": matrix.tolist(), "false_positive_standard": int(matrix[0, 1]),
            "missed_targets": int(matrix[1, 0]), "target_groups": target_groups,
            "per_participant": per_person, "matrix_rows": "true", "matrix_columns": "predicted",
            "label_order": ["standard", "target"]}


def train_variant(args, reference, X, y, fit, validation, sample_weights, class_weights,
                  normalization, folder, checkpoint_path, provenance):
    settings = reference["arguments"]
    seed = int(settings["seed"])
    batch_size = int(settings["batch_size"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    batches = DataLoader(TensorDataset(torch.from_numpy(X[fit]), torch.from_numpy(y[fit]),
                                      torch.from_numpy(sample_weights)),
                         batch_size=batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_batches = loader(X[validation], y[validation], batch_size, False, seed)
    model = make_model(reference["model"], X.shape[1], X.shape[2]).to(args.device)
    # Match the original trainer's evaluation-mode probe before fitting.
    model.eval()
    with torch.inference_mode():
        model(torch.zeros(2, X.shape[1], X.shape[2], device=args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]),
                                 weight_decay=float(settings["weight_decay"]))
    best_score, best_epoch, stale = -1.0, 0, 0
    best_state = None
    history = []
    started = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        for batch_X, batch_y, batch_weights in batches:
            batch_X, batch_y = batch_X.to(args.device), batch_y.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_loss(model(batch_X), batch_y, batch_weights.to(args.device), class_weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(batch_y)
        predicted = predict(model, val_batches, args.device)
        score = float(f1_score(y[validation], predicted, labels=[0, 1], average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": loss_total / int(fit.sum()), "val_macro_f1": score})
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            checkpoint = dict(reference)
            checkpoint.update(state_dict=best_state, epoch=epoch, validation_macro_f1=score,
                              normalization_mean_uv=normalization[0].tolist(),
                              normalization_std_uv=normalization[1].tolist(), experiment=provenance,
                              arguments={**settings, "epochs": args.epochs, "device": args.device})
            with atomic_output(checkpoint_path) as output:
                torch.save(checkpoint, output)
        else:
            stale += 1
        save_json(folder / "history.json", history)
        print(f"{folder.name} epoch {epoch}: loss={history[-1]['train_loss']:.4f}, val macro-F1={score:.4f}", flush=True)
        if int(settings.get("patience", 0)) > 0 and stale >= int(settings["patience"]):
            break
    model.load_state_dict(best_state)
    predicted = predict(model, val_batches, args.device)
    return predicted, {"best_epoch": best_epoch, "elapsed_seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=REPO / "configs/splits.json")
    parser.add_argument("--reference-checkpoint", type=Path,
                        default=REPO / "results/checkpoints/dl/eeg_inception.pt")
    parser.add_argument("--timing-dir", type=Path, default=REPO / "results/analysis/response_timing")
    parser.add_argument("--metadata", type=Path, default=REPO / "data/raw/ds004621/task-oddball_eeg.json")
    parser.add_argument("--slow-multipliers", nargs="+", type=float, default=[1.0, 1.25])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-dir", type=Path, default=REPO / "results/analysis/rt_weighting")
    parser.add_argument("--checkpoint-dir", type=Path, default=REPO / "results/checkpoints/rt_weighting")
    args = parser.parse_args()
    if args.epochs < 1 or any(not np.isfinite(m) or m < 1 for m in args.slow_multipliers):
        parser.error("Epochs must be positive; multipliers must be finite and at least one.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this environment.")
    split = load_split(args.splits)
    split_hash = hashlib.sha256(args.splits.read_bytes()).hexdigest()
    reference = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=True)
    if reference["split_sha256"] != split_hash:
        raise ValueError("Reference checkpoint and splits.json differ.")
    fit_people = reference["fit_participants"]
    val_people = reference["validation_participants"]
    people = fit_people + val_people
    if (len(fit_people) != 30 or len(val_people) != 4 or len(set(people)) != len(people)
            or set(people) != set(split["train"]) or set(people) & set(split["test"])
            or reference["test_participants"] != split["test"]):
        raise ValueError("Expected the original 30 fit / 4 validation / 8 test participant split.")
    timing = json.loads((args.timing_dir / "summary.json").read_text("utf-8"))
    if set(timing["participants"]) != set(people):
        raise ValueError("RT inventory must cover the 34 training participants.")
    metadata = json.loads(args.metadata.read_text("utf-8"))
    X, y, subjects, names, times = load_selected(split, people)
    y = y.astype(np.int64)
    if (X.shape[1:] != (16, 129) or names != reference["channel_names"]
            or not np.array_equal(times, reference["times_s"])):
        raise ValueError("EEG axes differ from the reference checkpoint.")
    rt, samples = join_response_times(split, people, args.timing_dir / "trials.csv",
                                      float(metadata["SamplingFrequency"]))
    fit = np.isin(subjects, fit_people)
    validation = np.isin(subjects, val_people)
    usable = rt[fit & (y == 1) & np.isfinite(rt)]
    if len(usable) < 4:
        raise ValueError("Too few fitting targets with eligible responses.")
    lower, upper = np.percentile(usable, [25, 75])
    if lower >= upper:
        raise ValueError("Degenerate RT thresholds.")
    mean = X[fit].mean(axis=(0, 2), keepdims=True)
    std = X[fit].std(axis=(0, 2), keepdims=True)
    if (std <= 0).any() or not np.allclose(mean, reference["normalization_mean_uv"], atol=1e-5):
        raise ValueError("Fitting normalization differs from the reference.")
    if not np.allclose(std, reference["normalization_std_uv"], atol=1e-5):
        raise ValueError("Fitting standard deviations differ from the reference.")
    X = ((X - mean) / std).astype(np.float32)
    counts = np.bincount(y[fit], minlength=2)
    class_weights = torch.tensor(int(fit.sum()) / (2 * counts), dtype=torch.float32, device=args.device)
    output = args.output_dir / reference["model"]
    checkpoints = args.checkpoint_dir / reference["model"]
    checkpoints.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "scope": "Exploratory participant validation experiment B",
        "split_sha256": split_hash, "fit_participants": fit_people, "validation_participants": val_people,
        "reference_checkpoint": str(args.reference_checkpoint),
        "reference_checkpoint_sha256": hashlib.sha256(args.reference_checkpoint.read_bytes()).hexdigest(),
        "trials_sha256": hashlib.sha256((args.timing_dir / "trials.csv").read_bytes()).hexdigest(),
        "matching_rule": timing["matching_rule"],
        "rt_boundaries_ms": {"fit_target_q25": float(lower), "fit_target_q75": float(upper)},
        "loss": "sum(class_weight * normalized_RT_weight * CE) / sum(batch_class_weights)",
        "rt_weight_normalization": "mean target RT weight = 1 on all fitting targets, including missing RT",
        "class_weights": class_weights.cpu().tolist(), "epochs": args.epochs,
        "seed": int(reference["arguments"]["seed"]), "decision": "argmax logits (fixed threshold)",
        "selection": "best pooled validation macro-F1 per run",
        "torch_version": str(torch.__version__), "device": args.device,
        "reference_training_arguments": reference["arguments"],
    }
    save_json(output / "protocol.json", provenance)
    save_json(output / "summary.json", {**provenance, "status": "running"})
    # Always run the paired control first, with identical initialization and shuffle.
    multipliers = list(dict.fromkeys([1.0] + args.slow_multipliers))
    results = {}
    prediction_rows = []
    val_groups = reaction_groups(rt[validation], lower, upper)
    for multiplier in multipliers:
        tag = f"slow_{multiplier:g}"
        sample_weights = rt_weights(y[fit], rt[fit], upper, multiplier)
        experiment = {**provenance, "slow_multiplier": multiplier}
        predicted, training = train_variant(args, reference, X, y, fit, validation, sample_weights,
                                             class_weights, (mean, std), output / tag,
                                             checkpoints / f"{tag}.pt", experiment)
        result = evaluate(y[validation], predicted, subjects[validation], rt[validation], lower, upper)
        result.update(training, slow_multiplier=multiplier,
                      delta_macro_f1_vs_control=result["macro_f1"] - results.get("slow_1", result)["macro_f1"])
        results[tag] = result
        save_json(output / tag / "validation.json", result)
        for subject, sample, actual, pred, latency, group in zip(
                subjects[validation], samples[validation], y[validation], predicted, rt[validation], val_groups):
            prediction_rows.append([tag, subject, int(sample), int(actual), int(pred),
                                    float(latency) if np.isfinite(latency) else "",
                                    group if actual == 1 else "standard"])
        print(f"{tag}: validation macro-F1={result['macro_f1']:.4f}, delta={result['delta_macro_f1_vs_control']:+.4f}", flush=True)
    summary = {**provenance, "status": "complete", "runs": results,
               "original_checkpoint_validation_macro_f1": reference["validation_macro_f1"],
               "control_delta_vs_original": results["slow_1"]["macro_f1"] - reference["validation_macro_f1"],
               "interpretation": "Same previously used validation participants; confirm gains across participant folds and seeds before final test evaluation."}
    save_json(output / "summary.json", summary)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["run", "subject", "raw_event_sample", "true_label", "predicted_label",
                     "target_rt_ms", "target_rt_group"])
    writer.writerows(prediction_rows)
    with atomic_output(output / "predictions.csv") as stream:
        stream.write(buffer.getvalue().encode())
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
