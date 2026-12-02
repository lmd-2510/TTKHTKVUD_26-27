"""Fit xDAWN + a selected CNN, select on validation, evaluate test."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from importlib.metadata import version

import numpy as np
import torch
from torch import nn

from download_data import REPO, atomic_output
from evaluate_selected_test import metrics
from extract_features import load_split
from train_dl import loader, make_model, save_json
from tune_thresholds import threshold_curve, write_csv
from visualize import infer, load_selected


def project(X_uv, filters):
    """Apply the saved spatial matrix to individual epochs in volts."""
    return np.einsum("kc,nct->nkt", np.asarray(filters, dtype=np.float64),
                     X_uv.astype(np.float64) * 1e-6).astype(np.float32)


def fit_filters(X_uv, y, names, components):
    import mne
    from mne.preprocessing import Xdawn

    events = np.column_stack((np.arange(len(y)) * (X_uv.shape[2] + 1),
                              np.zeros(len(y), dtype=int), y + 1)).astype(int)
    epochs = mne.EpochsArray(
        X_uv.astype(np.float64) * 1e-6, mne.create_info(names, 128, "eeg"),
        events=events, event_id={"standard": 1, "target": 2}, tmin=0,
        baseline=None, verbose="ERROR")
    xdawn = Xdawn(n_components=components, correct_overlap=False, reg="oas")
    xdawn.fit(epochs)
    order = list(xdawn.filters_)
    filters = np.concatenate([xdawn.filters_[label][:components] for label in order])
    expected = xdawn.transform(epochs.get_data()[:2])
    actual = project(X_uv[:2], filters)
    if (filters.shape != (2 * components, len(names))
            or not np.isfinite(filters).all()
            or not np.allclose(actual, expected, rtol=1e-5, atol=1e-12)):
        raise ValueError("Saved xDAWN projection differs from MNE transform.")
    return filters, order


def fit_normalization(X):
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid fitting component normalization.")
    return mean, std


def normalize(X, mean, std):
    result = ((X - mean) / std).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite normalized component data.")
    return result


def train_candidate(args, X, y, val_X, val_y, checkpoint, path, history_path):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    batches = loader(X, y, args.batch_size, True, args.seed)
    model = make_model(args.model, X.shape[1], X.shape[2]).to(args.device)
    model.eval()
    with torch.inference_mode():
        probe = model(torch.zeros(2, X.shape[1], X.shape[2], device=args.device))
    if probe.shape != (2, 2) or not torch.isfinite(probe).all():
        raise ValueError("Invalid EEG-Inception output.")
    counts = np.bincount(y, minlength=2)
    weights = torch.tensor(len(y) / (2 * counts), dtype=torch.float32, device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=weights)
    best, state, history = -1., None, []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for batch_X, batch_y in batches:
            batch_X, batch_y = batch_X.to(args.device), batch_y.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_X), batch_y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_y)
        probabilities = infer(model, val_X, args.batch_size, args.device)
        score = metrics(val_y, probabilities.argmax(1))["macro_f1"]
        history.append({"epoch": epoch, "train_loss": total / len(y), "val_macro_f1": score})
        if score > best:
            best = score
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            checkpoint.update(state_dict=state, epoch=epoch, validation_macro_f1=score,
                              class_weights=weights.cpu().tolist(),
                              parameters=sum(p.numel() for p in model.parameters()))
            with atomic_output(path) as stream:
                torch.save(checkpoint, stream)
        save_json(history_path, history)
        print(f"k={checkpoint['components_per_class']} epoch {epoch}: val macro-F1={score:.4f}", flush=True)
    model.load_state_dict(state)
    probabilities = infer(model, val_X, args.batch_size, args.device)
    return probabilities, checkpoint, time.monotonic() - started


def train(args, split, split_hash):
    reference = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=True)
    fit_people, val_people = reference["fit_participants"], reference["validation_participants"]
    people = fit_people + val_people
    if (reference["split_sha256"] != split_hash or len(fit_people) != 30 or len(val_people) != 4
            or len(set(people)) != 34 or set(people) != set(split["train"])
            or set(people) & set(split["test"]) or reference["test_participants"] != split["test"]):
        raise ValueError("Expected the established 30 fit / 4 validation / 8 test split.")
    X, y, subjects, names, times = load_selected(split, people)
    y = y.astype(np.int64)
    if (X.shape[1:] != (16, 129) or names != reference["channel_names"]
            or not np.array_equal(times, reference["times_s"])):
        raise ValueError("EEG axes differ from the original experiment.")
    fit = np.isin(subjects, fit_people)
    val = np.isin(subjects, val_people)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        "model": f"xdawn_{args.model}", "backbone_model": args.model, "split_sha256": split_hash,
        "fit_participants": fit_people, "validation_participants": val_people,
        "test_participants": split["test"], "channel_names": names, "times_s": times.tolist(),
        "reference_checkpoint_sha256": hashlib.sha256(args.reference_checkpoint.read_bytes()).hexdigest(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "mne_version": version("mne"), "torch_version": str(torch.__version__),
        "braindecode_version": version("braindecode"),
        "spatial_filter": {"reg": "oas", "correct_overlap": False, "input_units": "V"},
        "selection": "Best argmax validation epoch per k, then best threshold and k by validation macro-F1.",
        "decision_rule": "target if target softmax score > threshold; otherwise standard",
        "sources": ["https://doi.org/10.1109/TBME.2009.2012869", "https://arxiv.org/abs/2611.17101"],
    }
    save_json(args.output_dir / "protocol.json", protocol)
    save_json(args.output_dir / "summary.json", {**protocol, "status": "running"})
    candidates, rows, curves = {}, [], []
    for k in dict.fromkeys(args.components):
        print(f"Fitting xDAWN k={k} on {len(fit_people)} people", flush=True)
        filters, event_order = fit_filters(X[fit], y[fit], names, k)
        fit_X = project(X[fit], filters)
        mean, std = fit_normalization(fit_X)
        val_X = normalize(project(X[val], filters), mean, std)
        fit_X = normalize(fit_X, mean, std)
        checkpoint = {
            **protocol, "components_per_class": k, "n_components_total": len(filters),
            "filter_event_order": event_order, "filters": torch.from_numpy(filters.copy()),
            "normalization_mean": mean.tolist(), "normalization_std": std.tolist(),
        }
        path = args.checkpoint_dir / f"k_{k}.pt"
        probabilities, checkpoint, elapsed = train_candidate(
            args, fit_X, y[fit], val_X, y[val], checkpoint, path, args.output_dir / f"k_{k}_history.json")
        p = probabilities[:, 1].astype(np.float64)
        curve, best = threshold_curve(y[val], p)
        result = {
            "checkpoint": str(path.resolve()), "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "components_per_class": k, "n_components_total": len(filters), "epoch": checkpoint["epoch"],
            "threshold": best["threshold"], "validation_before_threshold": metrics(y[val], probabilities.argmax(1)),
            "validation_after_threshold": metrics(y[val], (p > best["threshold"]).astype(int)),
            "elapsed_seconds": elapsed,
        }
        candidates[str(k)] = result
        save_json(args.output_dir / f"k_{k}_validation.json", result)
        rows.extend([k, subject, int(actual), float(score)] for subject, actual, score in zip(subjects[val], y[val], p))
        curves.extend([k, row["threshold"], row["macro_f1"]] for row in curve)
    winner = max(candidates, key=lambda key: candidates[key]["validation_after_threshold"]["macro_f1"])
    selected = {**candidates[winner], "split_sha256": split_hash, "decision_rule": protocol["decision_rule"]}
    write_csv(args.output_dir / "validation_predictions.csv", ["k", "subject", "true_label", "target_probability"], rows)
    write_csv(args.output_dir / "threshold_curves.csv", ["k", "threshold", "macro_f1"], curves)
    save_json(args.output_dir / "selected_config.json", selected)
    save_json(args.output_dir / "summary.json", {**protocol, "status": "complete", "candidates": candidates,
                                               "selected_config": selected})
    print(f"Selected k={winner}, threshold={selected['threshold']:.6f}; ready for --stage test", flush=True)


def test(args, split, split_hash):
    if args.test_components is None:
        selected = json.loads((args.output_dir / "selected_config.json").read_text("utf-8"))
    else:
        protocol = json.loads((args.output_dir / "protocol.json").read_text("utf-8"))
        candidate = json.loads((args.output_dir / f"k_{args.test_components}_validation.json").read_text("utf-8"))
        if candidate["components_per_class"] != args.test_components:
            raise ValueError("Requested component count differs from the saved validation run.")
        selected = {**candidate, "split_sha256": protocol["split_sha256"],
                    "decision_rule": protocol["decision_rule"]}
    path = Path(selected["checkpoint"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (digest != selected["checkpoint_sha256"] or checkpoint["split_sha256"] != split_hash
            or selected["split_sha256"] != split_hash
            or checkpoint["model"] not in ("xdawn_eeg_inception", "xdawn_compact_eeg_cnn")
            or checkpoint["components_per_class"] != selected["components_per_class"]
            or len(checkpoint["fit_participants"]) != 30 or len(checkpoint["validation_participants"]) != 4
            or len(split["test"]) != 8
            or len(set(checkpoint["fit_participants"] + checkpoint["validation_participants"])) != 34
            or checkpoint["test_participants"] != split["test"]
            or set(checkpoint["fit_participants"] + checkpoint["validation_participants"]) != set(split["train"])
            or set(split["train"]) & set(split["test"])
            or not np.isfinite(selected["threshold"])
            or selected["decision_rule"] != checkpoint["decision_rule"]):
        raise ValueError("Selected checkpoint, split or threshold mismatch.")
    X, y, subjects, names, times = load_selected(split, split["test"])
    if names != checkpoint["channel_names"] or not np.array_equal(times, checkpoint["times_s"]):
        raise ValueError("Test axes differ from fitting data.")
    filters = checkpoint["filters"].numpy()
    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
    if (filters.shape != (checkpoint["n_components_total"], len(names))
            or mean.shape != (1, len(filters), 1) or std.shape != mean.shape
            or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("Invalid saved spatial filter or normalization.")
    X = normalize(project(X, filters), mean, std)
    backbone = checkpoint.get("backbone_model", "eeg_inception")
    if checkpoint["model"] != f"xdawn_{backbone}":
        raise ValueError("Checkpoint backbone metadata mismatch.")
    model = make_model(backbone, X.shape[1], X.shape[2]).to(args.device)
    model.load_state_dict(checkpoint["state_dict"])
    probabilities = infer(model, X, args.batch_size, args.device)
    if probabilities.shape != (len(y), 2) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid test scores.")
    p = probabilities[:, 1].astype(np.float64)
    predicted = (p > selected["threshold"]).astype(int)
    result = metrics(y, predicted)
    args.test_output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.test_output_dir / "predictions.csv", ["subject", "true_label", "target_probability", "predicted_label"],
              ([subject, int(actual), float(score), int(pred)] for subject, actual, score, pred in zip(subjects, y, p, predicted)))
    save_json(args.test_output_dir / "summary.json", {
        "status": "complete", "scope": "Test evaluation with validation-selected xDAWN and CNN",
        "model": checkpoint["model"], "backbone_model": backbone,
        **result, "selected_config": selected, "test_participants": split["test"],
        "fit_participants": checkpoint["fit_participants"],
        "validation_participants": checkpoint["validation_participants"],
        "per_participant": {subject: metrics(y[subjects == subject], predicted[subjects == subject]) for subject in split["test"]},
        "same_checkpoint_argmax_reference": metrics(y, probabilities.argmax(1)),
        "checkpoint_sha256": digest, "split_sha256": split_hash,
        "mne_fit_version": checkpoint["mne_version"], "torch_version": str(torch.__version__),
    })
    print(f"TEST macro-F1={result['macro_f1']:.6f}")
    print(f"Saved {args.test_output_dir / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "test"], default="train")
    parser.add_argument("--splits", type=Path, default=REPO / "configs/splits.json")
    parser.add_argument("--reference-checkpoint", type=Path, default=REPO / "results/checkpoints/dl/eeg_inception.pt")
    parser.add_argument("--components", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--model", choices=["eeg_inception", "compact_eeg_cnn"], default="eeg_inception")
    parser.add_argument("--test-components", type=int,
                        help="Test the saved k using its validation-selected threshold.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--test-output-dir", type=Path)
    args = parser.parse_args()
    experiment = "xdawn" if args.model == "eeg_inception" else "xdawn_cnn"
    args.output_dir = args.output_dir or REPO / "results/analysis" / experiment
    args.checkpoint_dir = args.checkpoint_dir or REPO / "results/checkpoints" / experiment
    if args.test_output_dir is None:
        args.test_output_dir = REPO / "results/metrics" / experiment
        if args.test_components is not None:
            args.test_output_dir = args.test_output_dir / f"k_{args.test_components}"
    if (min(args.epochs, args.batch_size) < 1 or any(k < 1 or k > 16 for k in args.components)
            or (args.test_components is not None and not 1 <= args.test_components <= 16)
            or not np.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not np.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error("Invalid epoch, batch, component count or optimizer settings.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this environment.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    split = load_split(args.splits)
    split_hash = hashlib.sha256(args.splits.read_bytes()).hexdigest()
    if args.stage == "train":
        train(args, split, split_hash)
    else:
        test(args, split, split_hash)


if __name__ == "__main__":
    main()
