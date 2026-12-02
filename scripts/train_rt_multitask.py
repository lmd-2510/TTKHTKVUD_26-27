"""Experiment C or B+C: paired EEG-Inception runs with an auxiliary target RT task."""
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
from train_dl import make_model, save_json
from train_rt_weighted import evaluate, rt_weights, weighted_loss
from visualize import load_selected


class RTMultiTask(nn.Module):
    """Attach a linear RT head to EEG-Inception's flattened shared features."""

    def __init__(self, backbone):
        super().__init__()
        children = list(backbone.named_children())
        if (not isinstance(backbone, nn.Sequential) or children[-1][0] != "final_layer"
                or not isinstance(backbone.final_layer.fc, nn.Linear)):
            raise ValueError("Expected Braindecode EEGInceptionERP with final_layer.fc Linear.")
        self.backbone = backbone
        # Auxiliary CPU initialization has its own RNG scope, preserving the original
        # main model initialization and subsequent training dropout sequence.
        with torch.random.fork_rng(devices=[]):
            self.rt_head = nn.Linear(backbone.final_layer.fc.in_features, 3)

    def forward_tasks(self, X):
        features = X
        for name, module in self.backbone.named_children():
            if name == "final_layer":
                break
            features = module(features)
        return self.backbone.final_layer(features), self.rt_head(features)

    def forward(self, X):
        return self.forward_tasks(X)[0]


def rt_labels(y, rt, lower, upper):
    """Only targets with eligible RT receive auxiliary labels 0/1/2."""
    labels = np.full(len(y), -1, dtype=np.int64)
    eligible = (y == 1) & np.isfinite(rt)
    labels[eligible & (rt <= lower)] = 0
    labels[eligible & (rt > lower) & (rt <= upper)] = 1
    labels[eligible & (rt > upper)] = 2
    return labels


def auxiliary_loss(logits, labels):
    eligible = labels >= 0
    if not eligible.any():
        return logits.sum() * 0.0
    return nn.functional.cross_entropy(logits[eligible], labels[eligible])


def infer_tasks(model, batches, device):
    model.eval()
    main_outputs, rt_outputs = [], []
    with torch.inference_mode():
        for X, _, _ in batches:
            main_logits, rt_logits = model.forward_tasks(X.to(device))
            if (main_logits.ndim != 2 or main_logits.shape[1] != 2
                    or rt_logits.shape != (len(X), 3)
                    or not torch.isfinite(main_logits).all() or not torch.isfinite(rt_logits).all()):
                raise ValueError("Invalid main/auxiliary model outputs.")
            main_outputs.append(main_logits.softmax(1).cpu().numpy())
            rt_outputs.append(rt_logits.argmax(1).cpu().numpy())
    return np.concatenate(main_outputs), np.concatenate(rt_outputs)


def auxiliary_metrics(labels, predicted):
    eligible = labels >= 0
    count = int(eligible.sum())
    if not count:
        return {"eligible_targets": 0, "accuracy": None, "macro_f1": None,
                "confusion_matrix": [[0] * 3 for _ in range(3)]}
    actual = labels[eligible]
    predicted = predicted[eligible]
    return {
        "eligible_targets": count, "accuracy": float((actual == predicted).mean()),
        "macro_f1": float(f1_score(actual, predicted, average="macro", labels=[0, 1, 2], zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2]).tolist(),
        "label_order": ["fast", "middle", "slow"], "matrix_rows": "true", "matrix_columns": "predicted",
    }


def train_variant(args, reference, X, y, aux_y, fit, validation, class_weights,
                  sample_weights, normalization, coefficient, folder, checkpoint_path, protocol):
    settings = reference["arguments"]
    seed = int(settings["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    batch_size = int(settings["batch_size"])
    fit_batches = DataLoader(
        TensorDataset(torch.from_numpy(X[fit]), torch.from_numpy(y[fit]), torch.from_numpy(aux_y[fit]),
                      torch.from_numpy(sample_weights)),
        batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_batches = DataLoader(
        TensorDataset(torch.from_numpy(X[validation]), torch.from_numpy(y[validation]),
                      torch.from_numpy(aux_y[validation])), batch_size=batch_size, shuffle=False,
        generator=torch.Generator().manual_seed(seed), num_workers=0)
    backbone = make_model("eeg_inception", X.shape[1], X.shape[2])
    model = RTMultiTask(backbone).to(args.device)
    model.eval()
    with torch.inference_mode():
        probe = torch.zeros(2, X.shape[1], X.shape[2], device=args.device)
        if not torch.equal(model(probe), model.backbone(probe)):
            raise ValueError("Multi-task main output differs from the original backbone.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]),
                                 weight_decay=float(settings["weight_decay"]))
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    best_score, best_epoch, best_state = -1.0, 0, None
    history = []
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        main_total, aux_total, combined_total, eligible_total = 0.0, 0.0, 0.0, 0
        for batch_X, batch_y, batch_aux, batch_weights in fit_batches:
            batch_X, batch_y, batch_aux = batch_X.to(args.device), batch_y.to(args.device), batch_aux.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            main_logits, rt_logits = model.forward_tasks(batch_X)
            if args.slow_multiplier == 1:
                main_loss = criterion(main_logits, batch_y)
            else:
                main_loss = weighted_loss(main_logits, batch_y, batch_weights.to(args.device), class_weights)
            rt_loss = auxiliary_loss(rt_logits, batch_aux)
            loss = main_loss + coefficient * rt_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite multi-task training loss.")
            loss.backward()
            optimizer.step()
            eligible_count = int((batch_aux >= 0).sum())
            main_total += main_loss.item() * len(batch_y)
            combined_total += loss.item() * len(batch_y)
            aux_total += rt_loss.item() * eligible_count
            eligible_total += eligible_count
        probabilities, rt_predicted = infer_tasks(model, val_batches, args.device)
        score = float(f1_score(y[validation], probabilities.argmax(1), labels=[0, 1],
                               average="macro", zero_division=0))
        rt_result = auxiliary_metrics(aux_y[validation], rt_predicted)
        history.append({"epoch": epoch, "train_loss": combined_total / int(fit.sum()),
                        "train_main_loss": main_total / int(fit.sum()),
                        "train_rt_loss": aux_total / eligible_total,
                        "val_macro_f1": score, "val_rt_macro_f1": rt_result["macro_f1"],
                        "val_rt_accuracy": rt_result["accuracy"]})
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            checkpoint = {
                "model": "eeg_inception_rt_multitask", "state_dict": best_state,
                "channel_names": reference["channel_names"], "times_s": reference["times_s"],
                "normalization_mean_uv": normalization[0].tolist(),
                "normalization_std_uv": normalization[1].tolist(), "epoch": epoch,
                "validation_macro_f1": score, "rt_lambda": coefficient,
                "slow_multiplier": args.slow_multiplier,
                "fit_participants": reference["fit_participants"],
                "validation_participants": reference["validation_participants"],
                "test_participants": reference["test_participants"],
                "split_sha256": protocol["split_sha256"], "experiment": protocol,
                "arguments": {**settings, "epochs": args.epochs, "patience": 0, "device": args.device,
                              "slow_multiplier": args.slow_multiplier},
            }
            with atomic_output(checkpoint_path) as stream:
                torch.save(checkpoint, stream)
        save_json(folder / "history.json", history)
        print(f"{folder.name} epoch {epoch}: main={history[-1]['train_main_loss']:.4f}, "
              f"RT={history[-1]['train_rt_loss']:.4f}, val macro-F1={score:.4f}", flush=True)
    model.load_state_dict(best_state)
    probabilities, rt_predicted = infer_tasks(model, val_batches, args.device)
    return probabilities, rt_predicted, {
        "best_epoch": best_epoch, "elapsed_seconds": time.monotonic() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
        "auxiliary_parameters": sum(p.numel() for p in model.rt_head.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=REPO / "configs/splits.json")
    parser.add_argument("--reference-checkpoint", type=Path,
                        default=REPO / "results/checkpoints/dl/eeg_inception.pt")
    parser.add_argument("--timing-dir", type=Path, default=REPO / "results/analysis/response_timing")
    parser.add_argument("--metadata", type=Path, default=REPO / "data/raw/ds004621/task-oddball_eeg.json")
    parser.add_argument("--rt-lambdas", nargs="+", type=float, default=[0.0, 0.1])
    parser.add_argument("--slow-multiplier", type=float, default=1.0,
                        help="1 for C; values above 1 enable B+C with target RT weight normalization.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-dir", type=Path, help="Default: rt_multitask for C, rt_combined for B+C.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Default follows the C or B+C experiment.")
    args = parser.parse_args()
    if args.epochs < 1 or any(not np.isfinite(value) or value < 0 for value in args.rt_lambdas):
        parser.error("Epochs must be positive and lambda values finite and nonnegative.")
    if not np.isfinite(args.slow_multiplier) or args.slow_multiplier < 1:
        parser.error("Slow multiplier must be finite and at least one.")
    experiment = "rt_combined" if args.slow_multiplier > 1 else "rt_multitask"
    args.output_dir = args.output_dir or REPO / "results/analysis" / experiment
    args.checkpoint_dir = args.checkpoint_dir or REPO / "results/checkpoints" / experiment
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this environment.")
    reference = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=True)
    split = load_split(args.splits)
    split_hash = hashlib.sha256(args.splits.read_bytes()).hexdigest()
    if reference["model"] != "eeg_inception" or reference["split_sha256"] != split_hash:
        raise ValueError("Expected the original EEG-Inception checkpoint with matching splits.json.")
    fit_people, val_people = reference["fit_participants"], reference["validation_participants"]
    people = fit_people + val_people
    if (len(fit_people) != 30 or len(val_people) != 4 or len(set(people)) != 34
            or set(people) != set(split["train"]) or set(people) & set(split["test"])
            or reference["test_participants"] != split["test"]):
        raise ValueError("Expected the original 30 fit / 4 validation / 8 test participant split.")
    timing = json.loads((args.timing_dir / "summary.json").read_text("utf-8"))
    if set(timing["participants"]) != set(people):
        raise ValueError("Timing inventory must cover the 34 training participants.")
    X, y, subjects, names, times = load_selected(split, people)
    y = y.astype(np.int64)
    if (X.shape[1:] != (16, 129) or names != reference["channel_names"]
            or not np.array_equal(times, reference["times_s"])):
        raise ValueError("EEG axes differ from the reference checkpoint.")
    metadata = json.loads(args.metadata.read_text("utf-8"))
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
    aux_y = rt_labels(y, rt, lower, upper)
    aux_counts = np.bincount(aux_y[fit & (aux_y >= 0)], minlength=3)
    if (aux_counts == 0).any():
        raise ValueError("All three RT groups must occur in the fitting data.")
    mean = X[fit].mean(axis=(0, 2), keepdims=True)
    std = X[fit].std(axis=(0, 2), keepdims=True)
    if ((std <= 0).any() or not np.allclose(mean, reference["normalization_mean_uv"], atol=1e-5)
            or not np.allclose(std, reference["normalization_std_uv"], atol=1e-5)):
        raise ValueError("Fitting normalization differs from the original checkpoint.")
    X = ((X - mean) / std).astype(np.float32)
    counts = np.bincount(y[fit], minlength=2)
    class_weights = torch.tensor(int(fit.sum()) / (2 * counts), dtype=torch.float32, device=args.device)
    sample_weights = rt_weights(y[fit], rt[fit], upper, args.slow_multiplier)
    from importlib.metadata import version
    protocol = {
        "scope": f"Exploratory participant validation experiment {experiment}",
        "model": "eeg_inception_rt_multitask", "split_sha256": split_hash,
        "fit_participants": fit_people, "validation_participants": val_people,
        "reference_checkpoint": str(args.reference_checkpoint),
        "reference_checkpoint_sha256": hashlib.sha256(args.reference_checkpoint.read_bytes()).hexdigest(),
        "trials_sha256": hashlib.sha256((args.timing_dir / "trials.csv").read_bytes()).hexdigest(),
        "matching_rule": timing["matching_rule"],
        "rt_boundaries_ms": {"fit_target_q25": float(lower), "fit_target_q75": float(upper)},
        "auxiliary_label_order": ["fast", "middle", "slow"],
        "auxiliary_fit_counts": aux_counts.tolist(),
        "auxiliary_mask": "target with eligible RT only; standard and missing RT have auxiliary label -1",
        "loss": "class-weighted binary CE with normalized slow-target weights + lambda * unweighted RT CE averaged over eligible batch targets",
        "slow_multiplier": args.slow_multiplier,
        "rt_weight_normalization": "mean target RT weight = 1 over all fitting targets, including missing RT",
        "control": "lambda 0 uses the same slow-target weighting as the auxiliary-task run",
        "class_weights": class_weights.cpu().tolist(), "epochs": args.epochs, "patience": 0,
        "seed": int(reference["arguments"]["seed"]), "decision": "argmax main logits (fixed threshold)",
        "selection": "best pooled binary validation macro-F1 per run",
        "reference_training_arguments": reference["arguments"],
        "torch_version": str(torch.__version__), "braindecode_version": version("braindecode"),
        "device": args.device,
    }
    output = args.output_dir / "eeg_inception"
    checkpoints = args.checkpoint_dir / "eeg_inception"
    output.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    save_json(output / "protocol.json", protocol)
    save_json(output / "summary.json", {**protocol, "status": "running"})
    results, rows = {}, []
    val_groups = reaction_groups(rt[validation], lower, upper)
    for coefficient in dict.fromkeys([0.0] + args.rt_lambdas):
        tag = f"lambda_{coefficient:g}"
        probabilities, rt_predicted, training = train_variant(
            args, reference, X, y, aux_y, fit, validation, class_weights, sample_weights, (mean, std), coefficient,
            output / tag, checkpoints / f"{tag}.pt", protocol)
        predicted = probabilities.argmax(1)
        result = evaluate(y[validation], predicted, subjects[validation], rt[validation], lower, upper)
        result.update(training, rt_lambda=coefficient, slow_multiplier=args.slow_multiplier,
                      auxiliary_validation=auxiliary_metrics(aux_y[validation], rt_predicted),
                      delta_macro_f1_vs_control=result["macro_f1"] - results.get("lambda_0", result)["macro_f1"])
        results[tag] = result
        save_json(output / tag / "validation.json", result)
        for subject, sample, actual, pred, probability, latency, group, aux_label, aux_pred in zip(
                subjects[validation], samples[validation], y[validation], predicted, probabilities[:, 1],
                rt[validation], val_groups, aux_y[validation], rt_predicted):
            rows.append([tag, subject, int(sample), int(actual), int(pred), float(probability),
                         float(latency) if np.isfinite(latency) else "", group if actual == 1 else "standard",
                         int(aux_label) if aux_label >= 0 else "", int(aux_pred) if aux_label >= 0 else ""])
        print(f"{tag}: validation macro-F1={result['macro_f1']:.4f}, "
              f"delta={result['delta_macro_f1_vs_control']:+.4f}", flush=True)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["run", "subject", "raw_event_sample", "true_label", "predicted_label",
                     "target_probability", "target_rt_ms", "target_rt_group", "true_rt_group_code", "predicted_rt_group_code"])
    writer.writerows(rows)
    with atomic_output(output / "predictions.csv") as stream:
        stream.write(buffer.getvalue().encode())
    save_json(output / "summary.json", {
        **protocol, "status": "complete", "runs": results,
        "original_checkpoint_validation_macro_f1": reference["validation_macro_f1"],
        "control_delta_vs_original": results["lambda_0"]["macro_f1"] - reference["validation_macro_f1"],
        "interpretation": "Same previously used validation participants; confirm gains across participant folds and seeds before final test evaluation.",
    })
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
