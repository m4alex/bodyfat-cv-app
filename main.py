from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from data.datasets import (
    META_FEATURE_NAMES,
    SplitResult,
    audit_records,
    build_bodym_records,
    build_hf_records,
    iter_group_kfold_indices,
    load_bodym_dataframe,
    make_dataset_bundle,
    split_records_grouped,
)
from data.pseudo_labels import (
    build_teacher_training_frame,
    load_measurement_model,
    pseudo_label_bodym,
    pseudo_label_hf,
    train_measurement_to_bf_model,
)
from models.architecture import build_model, count_parameters
from training.baselines import aggregate_metric_dicts, run_mean_baseline, run_metadata_baseline
from training.engine import collect_predictions, evaluate, fit
from training.metrics import compute_regression_metrics
from utils.plots import (
    plot_bland_altman,
    plot_error_by_target,
    plot_history,
    plot_per_source_metrics,
    plot_prediction_scatter,
    plot_residual_histogram,
    plot_sample_inputs,
    plot_tolerance_bars,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(output_dir: Path):
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts").mkdir(parents=True, exist_ok=True)


def maybe_train_teacher(data_root: Path, output_dir: Path):
    teacher_dir = output_dir / "artifacts" / "measurement_to_bf"
    model_path = teacher_dir / "measurement_to_bf.joblib"
    if model_path.exists():
        return load_measurement_model(model_path), model_path
    teacher_df = build_teacher_training_frame(data_root)
    artifacts = train_measurement_to_bf_model(teacher_df, teacher_dir)
    print("Teacher measurement→BF model metrics:", artifacts.metrics)
    return load_measurement_model(artifacts.model_path), artifacts.model_path


def _save_json(path: Path, payload: Dict | List) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def build_project_records(data_root: Path, teacher_model, output_dir: Path, disable_hf: bool) -> list:
    records = []
    bodym_root = data_root / "bodym"
    if bodym_root.exists():
        bodym_csv = output_dir / "artifacts" / "bodym_pseudo_labels.csv"
        bodym_summary_json = output_dir / "artifacts" / "bodym_pseudo_label_summary.json"
        if not bodym_csv.exists():
            bodym_df = load_bodym_dataframe(bodym_root)
            pseudo_label_bodym(bodym_df, teacher_model, output_csv=bodym_csv, summary_json=bodym_summary_json)
            print(f"Saved BodyM pseudo labels to: {bodym_csv}")
        bodym_records = build_bodym_records(bodym_root, pseudo_label_csv=bodym_csv)
        records.extend(bodym_records)
        print(f"BodyM records: {len(bodym_records)}")

    hf_root = data_root / "hf_body_measurements"
    if (not disable_hf) and hf_root.exists():
        try:
            hf_csv = output_dir / "artifacts" / "hf_pseudo_labels.csv"
            hf_summary_json = output_dir / "artifacts" / "hf_pseudo_label_summary.json"
            if not hf_csv.exists():
                from data.datasets import build_hf_dataframe

                hf_df = build_hf_dataframe(hf_root)
                pseudo_label_hf(hf_df, teacher_model, output_csv=hf_csv, summary_json=hf_summary_json)
            hf_records = build_hf_records(hf_root, teacher_model=teacher_model, output_csv=hf_csv)
            records.extend(hf_records)
            print(f"HF photo records: {len(hf_records)}")
        except Exception as e:
            print(f"HF dataset skipped: {e}")

    if not records:
        raise RuntimeError("No training records could be built. Make sure BodyM is present, and optionally HF body measurements too.")
    return records


def evaluate_per_source(records, y_true, y_pred, tolerance: float = 2.0) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    if len(records) != len(y_true) or len(records) != len(y_pred):
        raise ValueError("records and predictions must have matching lengths")
    by_source: Dict[str, List[int]] = {}
    for i, rec in enumerate(records):
        by_source.setdefault(rec.source_name, []).append(i)
    for source, idxs in sorted(by_source.items()):
        yt = np.asarray(y_true)[idxs]
        yp = np.asarray(y_pred)[idxs]
        out[source] = compute_regression_metrics(yt, yp, tolerance=tolerance)
        out[source]["count"] = int(len(idxs))
    out["combined"] = compute_regression_metrics(y_true, y_pred, tolerance=tolerance)
    out["combined"]["count"] = int(len(y_true))
    return out


def train_torch_model(model_kind: str, split_result: SplitResult, args, output_dir: Path, seed: int, device) -> Dict[str, object]:
    set_seed(seed)
    bundle = make_dataset_bundle(split_result, batch_size=args.batch_size, num_workers=args.num_workers, augment_train=args.augment_train)
    train_ds = bundle["train_ds"]
    val_ds = bundle["val_ds"]
    test_ds = bundle["test_ds"]
    loaders = bundle["loaders"]

    model = build_model(model_kind=model_kind, in_channels=2, meta_features=len(META_FEATURE_NAMES)).to(device)
    loss_fn = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    print(f"\n[{model_kind}] seed={seed} | params={count_parameters(model):,} | train/val/test={len(train_ds)}/{len(val_ds)}/{len(test_ds)}")
    fit_out = fit(
        model=model,
        loaders=loaders,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        epochs=args.epochs,
        tolerance=args.tolerance,
        scheduler=scheduler,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_metric="mae",
    )

    if fit_out["best_state"] is not None:
        model.load_state_dict(fit_out["best_state"])

    test_metrics = evaluate(model, loaders["test"], loss_fn, device, tolerance=args.tolerance)
    y_true, y_pred = collect_predictions(model, loaders["test"], device)
    per_source = evaluate_per_source(test_ds.records, y_true, y_pred, tolerance=args.tolerance)

    run_name = f"{model_kind}_seed{seed}"
    figures_dir = output_dir / "figures" / run_name
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_history(fit_out["history"], figures_dir)
    plot_prediction_scatter(y_true, y_pred, figures_dir)
    plot_bland_altman(y_true, y_pred, figures_dir)
    plot_residual_histogram(y_true, y_pred, figures_dir)
    plot_error_by_target(y_true, y_pred, figures_dir)
    plot_tolerance_bars(y_true, y_pred, figures_dir)
    plot_sample_inputs(loaders["train"], figures_dir)
    plot_per_source_metrics(per_source, figures_dir)

    ckpt_path = output_dir / "checkpoints" / f"{run_name}.pt"
    torch.save(model.state_dict(), ckpt_path)

    result = {
        "model_kind": model_kind,
        "seed": seed,
        "num_parameters": count_parameters(model),
        "best_epoch": fit_out["best_epoch"],
        "best_val_mae": fit_out["best_score"],
        "test_metrics": test_metrics,
        "per_source_test_metrics": per_source,
        "checkpoint": str(ckpt_path),
        "history": fit_out["history"],
    }
    _save_json(output_dir / "artifacts" / f"{run_name}_summary.json", result)
    return result


def aggregate_torch_results(results: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    grouped: Dict[str, List[Dict[str, float]]] = {}
    for item in results:
        grouped.setdefault(str(item["model_kind"]), []).append(item["test_metrics"])
    return {name: aggregate_metric_dicts(metrics_list) for name, metrics_list in grouped.items()}


def run_grouped_cv(model_kind: str, records, args, output_dir: Path, device) -> Dict[str, object]:
    fold_payloads: List[Dict[str, object]] = []
    for fold_idx, trainval_records, test_records in iter_group_kfold_indices(records, n_splits=args.cv_folds, seed=args.cv_seed):
        print(f"\n[CV] {model_kind} | fold {fold_idx}/{args.cv_folds} | trainval={len(trainval_records)} | test={len(test_records)}")
        inner_split = split_records_grouped(trainval_records, val_size=args.cv_val_size, test_size=args.cv_test_size, seed=args.cv_seed + fold_idx)
        # Replace fold-level test set with held-out fold records.
        split_result = SplitResult(train_records=inner_split.train_records, val_records=inner_split.val_records, test_records=list(test_records), audit=inner_split.audit)
        result = train_torch_model(model_kind=model_kind, split_result=split_result, args=args, output_dir=output_dir / "cv_runs", seed=args.cv_seed + fold_idx, device=device)
        fold_payloads.append({
            "fold": fold_idx,
            "test_metrics": result["test_metrics"],
            "per_source_test_metrics": result["per_source_test_metrics"],
        })
    summary = {
        "model_kind": model_kind,
        "cv_folds": args.cv_folds,
        "aggregate_test_metrics": aggregate_metric_dicts([fp["test_metrics"] for fp in fold_payloads]),
        "folds": fold_payloads,
    }
    return summary


def parse_seed_list(seeds_arg: str) -> List[int]:
    return [int(x.strip()) for x in seeds_arg.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the reworked body-fat regression model without 3DPatBody.")
    parser.add_argument("--data_root", type=str, default="./datasets")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--disable_hf", action="store_true")
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--seeds", type=str, default="42,52,62,72,82")
    parser.add_argument("--model_kinds", type=str, default="image_only,image_meta")
    parser.add_argument("--early_stopping_patience", type=int, default=7)
    parser.add_argument("--augment_train", action="store_true")
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--cv_seed", type=int, default=123)
    parser.add_argument("--cv_val_size", type=float, default=0.15)
    parser.add_argument("--cv_test_size", type=float, default=0.15)
    parser.add_argument("--skip_cv", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    ensure_dirs(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher_model, teacher_path = maybe_train_teacher(data_root, output_dir)
    print(f"Teacher model: {teacher_path}")

    records = build_project_records(data_root, teacher_model, output_dir, disable_hf=args.disable_hf)
    overall_audit = audit_records(records, split_name="all_records")
    _save_json(output_dir / "artifacts" / "all_records_audit.json", overall_audit)

    seeds = parse_seed_list(args.seeds)
    model_kinds = [m.strip() for m in args.model_kinds.split(",") if m.strip()]

    baseline_runs: List[Dict[str, object]] = []
    torch_runs: List[Dict[str, object]] = []

    for seed in seeds:
        set_seed(seed)
        split_result = split_records_grouped(records, val_size=args.val_size, test_size=args.test_size, seed=seed)
        _save_json(output_dir / "artifacts" / f"split_audit_seed{seed}.json", split_result.audit)

        mean_res = run_mean_baseline(split_result.train_records, split_result.test_records, tolerance=args.tolerance)
        meta_res = run_metadata_baseline(split_result.train_records, split_result.test_records, random_state=seed, tolerance=args.tolerance)
        baseline_run = {
            "seed": seed,
            "mean_predictor": mean_res.metrics,
            "metadata_only": meta_res.metrics,
        }
        baseline_runs.append(baseline_run)
        _save_json(output_dir / "artifacts" / f"baseline_seed{seed}.json", baseline_run)

        for model_kind in model_kinds:
            result = train_torch_model(model_kind=model_kind, split_result=split_result, args=args, output_dir=output_dir, seed=seed, device=device)
            torch_runs.append(result)

    baseline_summary = {
        "mean_predictor": aggregate_metric_dicts([x["mean_predictor"] for x in baseline_runs]),
        "metadata_only": aggregate_metric_dicts([x["metadata_only"] for x in baseline_runs]),
    }
    torch_summary = aggregate_torch_results(torch_runs)
    comparison_summary = {
        "teacher_model": str(teacher_path),
        "metadata_features": META_FEATURE_NAMES,
        "repeated_seeds": seeds,
        "baseline_summary": baseline_summary,
        "torch_model_summary": torch_summary,
        "status": "Current model should be treated as a baseline until image+metadata consistently beats metadata-only on grouped splits and grouped CV.",
    }
    _save_json(output_dir / "artifacts" / "baseline_comparison_summary.json", comparison_summary)

    if not args.skip_cv and args.cv_folds >= 2:
        cv_summary = run_grouped_cv("image_meta", records, args, output_dir, device)
        _save_json(output_dir / "artifacts" / "grouped_cv_image_meta_summary.json", cv_summary)
    else:
        cv_summary = {"skipped": True}

    final_summary = {
        "teacher_model": str(teacher_path),
        "all_records_audit": overall_audit,
        "baseline_summary": baseline_summary,
        "torch_model_summary": torch_summary,
        "grouped_cv": cv_summary,
        "key_message": "Most important next step is to verify the image+metadata student beats metadata-only and mean baselines across trustworthy grouped splits.",
    }
    final_summary_path = _save_json(output_dir / "artifacts" / "training_summary.json", final_summary)

    print("\n=== Repeated-seed baseline summary ===")
    print(json.dumps(baseline_summary, indent=2))
    print("\n=== Repeated-seed torch summary ===")
    print(json.dumps(torch_summary, indent=2))
    print(f"\nSaved final summary: {final_summary_path}")


if __name__ == "__main__":
    main()