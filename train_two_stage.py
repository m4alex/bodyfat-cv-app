from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data.datasets import (
    SplitResult,
    build_bodym_records,
    build_hf_records,
    decode_metadata_vector,
    iter_group_kfold_indices,
    load_bodym_dataframe,
    split_records_grouped,
)
from data.measurement_datasets import (
    MEASUREMENT_TARGET_NAMES,
    MeasurementSampleRecord,
    MeasurementTargetNormalizer,
    build_image_measurement_records,
    make_measurement_dataloaders,
    measurement_records_audit,
)
from data.pseudo_labels import (
    build_teacher_training_frame,
    load_measurement_model,
    pseudo_label_bodym,
    pseudo_label_hf,
    train_measurement_to_bf_model,
)
from data.stage2_tabular import (
    STAGE2_FEATURE_NAMES,
    TabularPreprocessor,
    build_stage2_feature_dict,
    make_stage2_dataloaders,
    sanitize_stage2_measurements,
)
from models.architecture import BFMeasurementMLP, MeasurementRegressionModel, count_parameters
from training.baselines import aggregate_metric_dicts
from training.measurement_engine import (
    collect_measurement_predictions,
    evaluate_measurement_model,
    fit_measurement_model,
    masked_huber_loss,
)
from training.metrics import compute_regression_metrics
from training.tabular_engine import collect_tabular_predictions, evaluate_tabular, fit_tabular_regressor
from utils.plots import (
    plot_bland_altman,
    plot_error_by_target,
    plot_per_source_metrics,
    plot_prediction_scatter,
    plot_residual_histogram,
    plot_tolerance_bars,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(output_dir: Path) -> None:
    (output_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: Dict | List) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def maybe_train_teacher(data_root: Path, output_dir: Path):
    teacher_dir = output_dir / "artifacts" / "measurement_to_bf_teacher_rf"
    model_path = teacher_dir / "measurement_to_bf.joblib"
    if model_path.exists():
        return load_measurement_model(model_path), model_path
    teacher_df = build_teacher_training_frame(data_root)
    artifacts = train_measurement_to_bf_model(teacher_df, teacher_dir)
    print("Teacher RF measurement→BF metrics:", artifacts.metrics)
    return load_measurement_model(artifacts.model_path), artifacts.model_path


def build_bf_records(data_root: Path, teacher_model, output_dir: Path, disable_hf: bool) -> list:
    records = []
    bodym_root = data_root / "bodym"
    if bodym_root.exists():
        bodym_csv = output_dir / "artifacts" / "bodym_pseudo_labels.csv"
        bodym_summary_json = output_dir / "artifacts" / "bodym_pseudo_label_summary.json"
        if not bodym_csv.exists():
            bodym_df = load_bodym_dataframe(bodym_root)
            pseudo_label_bodym(bodym_df, teacher_model, output_csv=bodym_csv, summary_json=bodym_summary_json)
        records.extend(build_bodym_records(bodym_root, pseudo_label_csv=bodym_csv))

    hf_root = data_root / "hf_body_measurements"
    if (not disable_hf) and hf_root.exists():
        hf_csv = output_dir / "artifacts" / "hf_pseudo_labels.csv"
        hf_summary_json = output_dir / "artifacts" / "hf_pseudo_label_summary.json"
        if not hf_csv.exists():
            from data.datasets import build_hf_dataframe

            hf_df = build_hf_dataframe(hf_root)
            pseudo_label_hf(hf_df, teacher_model, output_csv=hf_csv, summary_json=hf_summary_json)
        try:
            records.extend(build_hf_records(hf_root, teacher_model=teacher_model, output_csv=hf_csv))
        except Exception as e:
            print(f"HF BF records skipped: {e}")

    if not records:
        raise RuntimeError("No BF records were built. BodyM and/or HF must be available.")
    return records


def save_stage1_prediction_csv(path: Path, records, y_true, y_pred, mask) -> Path:
    rows = []
    for rec, true_row, pred_row, mask_row in zip(records, y_true, y_pred, mask):
        base = {
            "group_id": rec.group_id,
            "source_name": rec.source_name,
            "subject_id": rec.subject_id,
        }
        for i, name in enumerate(MEASUREMENT_TARGET_NAMES):
            base[f"target_{name}"] = float(true_row[i]) if float(mask_row[i]) > 0.5 else np.nan
            base[f"pred_{name}"] = float(pred_row[i])
            base[f"has_{name}"] = int(mask_row[i] > 0.5)
        rows.append(base)
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def build_end_to_end_eval_measurement_records(bf_records: List) -> List[MeasurementSampleRecord]:
    records: List[MeasurementSampleRecord] = []
    zero_targets = [0.0] * len(MEASUREMENT_TARGET_NAMES)
    zero_mask = [0.0] * len(MEASUREMENT_TARGET_NAMES)
    for rec in bf_records:
        records.append(
            MeasurementSampleRecord(
                front_source=rec.front_source,
                side_source=rec.side_source,
                subject_id=rec.subject_id,
                source_name=rec.source_name,
                targets=list(zero_targets),
                target_mask=list(zero_mask),
                metadata=list(getattr(rec, "metadata", [])),
                front_is_npy=getattr(rec, "front_is_npy", False),
                side_is_npy=getattr(rec, "side_is_npy", False),
                front_kind=getattr(rec, "front_kind", "auto"),
                side_kind=getattr(rec, "side_kind", "auto"),
            )
        )
        setattr(records[-1], "target", float(rec.target))
    return records


def build_stage2_frame_from_stage1_predictions(
    measurement_model,
    measurement_loader,
    measurement_records,
    measurement_normalizer: MeasurementTargetNormalizer,
    device,
) -> Dict[str, object]:
    _, y_pred_meas, _ = collect_measurement_predictions(
        measurement_model,
        measurement_loader,
        device,
        normalizer=measurement_normalizer,
    )

    rows = []
    clip_counts = {k: 0 for k in MEASUREMENT_TARGET_NAMES}

    for rec, pred_row in zip(measurement_records, y_pred_meas):
        decoded = decode_metadata_vector(
            getattr(rec, "metadata", [0.0, 0.0, 0.0, 0.0, -1.0])
        )

        raw_predicted_measurements = {
            name: float(pred_row[i]) for i, name in enumerate(MEASUREMENT_TARGET_NAMES)
        }

        cleaned_measurements = sanitize_stage2_measurements(
            raw_predicted_measurements,
            fallback_height_cm=decoded.get("height_cm", np.nan),
            fallback_weight_kg=decoded.get("weight_kg", np.nan),
        )

        for name in MEASUREMENT_TARGET_NAMES:
            raw_val = raw_predicted_measurements.get(name, np.nan)
            clean_val = cleaned_measurements.get(name, np.nan)
            if np.isfinite(raw_val) and np.isfinite(clean_val) and abs(raw_val - clean_val) > 1e-6:
                clip_counts[name] += 1

        feat = build_stage2_feature_dict(
            predicted_measurements=cleaned_measurements,
            age_years=decoded.get("age_years", np.nan),
            sex_code=float(decoded.get("sex_code", -1.0)),
        )

        row = {
            "group_id": f"{rec.source_name}::{rec.subject_id}",
            "source_name": rec.source_name,
            "subject_id": rec.subject_id,
            "body_fat_percent": float(rec.target),
            "target_bf_percent": float(rec.target),
        }

        for name in STAGE2_FEATURE_NAMES:
            val = feat.get(name, np.nan)
            row[name] = float(val) if pd.notna(val) else np.nan

        for name in MEASUREMENT_TARGET_NAMES:
            row[f"raw_pred_{name}"] = float(raw_predicted_measurements.get(name, np.nan))
            row[f"used_{name}"] = float(cleaned_measurements.get(name, np.nan))

        row["decoded_height_cm"] = float(decoded.get("height_cm", np.nan))
        row["decoded_weight_kg"] = float(decoded.get("weight_kg", np.nan))
        row["decoded_age_years"] = float(decoded.get("age_years", np.nan))
        row["decoded_sex_code"] = float(decoded.get("sex_code", -1.0))

        rows.append(row)

    return {
        "df": pd.DataFrame(rows),
        "clip_counts": clip_counts,
    }


def run_end_to_end_two_stage(
    measurement_model,
    measurement_loader,
    measurement_records,
    measurement_normalizer: MeasurementTargetNormalizer,
    stage2_model,
    stage2_preprocessor: TabularPreprocessor,
    device,
    tolerance: float = 2.0,
) -> Dict[str, object]:
    _, y_pred_meas, _ = collect_measurement_predictions(
        measurement_model, measurement_loader, device, normalizer=measurement_normalizer
    )

    feature_rows = []
    rows = []
    clip_counts = {k: 0 for k in MEASUREMENT_TARGET_NAMES}

    for rec, pred_row in zip(measurement_records, y_pred_meas):
        decoded = decode_metadata_vector(getattr(rec, "metadata", [0.0, 0.0, 0.0, 0.0, -1.0]))

        raw_predicted_measurements = {
            name: float(pred_row[i]) for i, name in enumerate(MEASUREMENT_TARGET_NAMES)
        }

        cleaned_measurements = sanitize_stage2_measurements(
            raw_predicted_measurements,
            fallback_height_cm=decoded.get("height_cm", np.nan),
            fallback_weight_kg=decoded.get("weight_kg", np.nan),
        )

        for name in MEASUREMENT_TARGET_NAMES:
            raw_val = raw_predicted_measurements.get(name, np.nan)
            clean_val = cleaned_measurements.get(name, np.nan)
            if np.isfinite(raw_val) and np.isfinite(clean_val) and abs(raw_val - clean_val) > 1e-6:
                clip_counts[name] += 1

        feat = build_stage2_feature_dict(
            predicted_measurements=cleaned_measurements,
            age_years=decoded.get("age_years", np.nan),
            sex_code=float(decoded.get("sex_code", -1.0)),
        )
        feature_rows.append(feat)

        row = {
            "group_id": f"{rec.source_name}::{rec.subject_id}",
            "source_name": rec.source_name,
            "subject_id": rec.subject_id,
            "target_bf_percent": float(rec.target),
        }
        for name in MEASUREMENT_TARGET_NAMES:
            row[f"raw_pred_{name}"] = float(raw_predicted_measurements.get(name, np.nan))
            row[f"used_{name}"] = float(cleaned_measurements.get(name, np.nan))
        row["decoded_height_cm"] = float(decoded.get("height_cm", np.nan))
        row["decoded_weight_kg"] = float(decoded.get("weight_kg", np.nan))
        row["decoded_age_years"] = float(decoded.get("age_years", np.nan))
        row["decoded_sex_code"] = float(decoded.get("sex_code", -1.0))
        rows.append(row)

    x = stage2_preprocessor.transform_frame(pd.DataFrame(feature_rows))
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device)
    stage2_model.eval()
    with torch.no_grad():
        bf_pred = stage2_model(x_tensor).detach().cpu().numpy()

    bf_true = np.asarray([float(r.target) for r in measurement_records], dtype=np.float32)
    metrics = compute_regression_metrics(bf_true, bf_pred, tolerance=tolerance)

    for row, pred_bf, feat in zip(rows, bf_pred, feature_rows):
        row["predicted_bf_percent"] = float(pred_bf)
        row.update({f"stage2_{k}": float(v) if pd.notna(v) else np.nan for k, v in feat.items()})

    print("[end2end] measurement overrides/clamps:", clip_counts)

    return {
        "metrics": metrics,
        "predictions_df": pd.DataFrame(rows),
    }


def _group_ids(records: Sequence) -> set[str]:
    out = set()
    for rec in records:
        if hasattr(rec, "group_id"):
            out.add(str(rec.group_id))
        else:
            out.add(f"{rec.source_name}::{rec.subject_id}")
    return out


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


def aggregate_per_source_metric_dicts(metric_payloads: Sequence[Dict[str, Dict[str, float]]]) -> Dict[str, object]:
    if not metric_payloads:
        return {}
    sources = sorted({source for payload in metric_payloads for source in payload})
    out: Dict[str, object] = {}
    for source in sources:
        rows = [payload[source] for payload in metric_payloads if source in payload]
        out[source] = {
            "runs": len(rows),
            "metrics": aggregate_metric_dicts(rows),
        }
    return out


def parse_seed_list(seeds_arg: str) -> List[int]:
    return [int(x.strip()) for x in seeds_arg.split(",") if x.strip()]


def align_measurement_records_to_bf_split(
    measurement_records_all: Sequence[MeasurementSampleRecord],
    bf_split: SplitResult,
) -> Dict[str, object]:
    bf_val_groups = _group_ids(bf_split.val_records)
    bf_test_groups = _group_ids(bf_split.test_records)

    train_records: List[MeasurementSampleRecord] = []
    val_records: List[MeasurementSampleRecord] = []
    test_records: List[MeasurementSampleRecord] = []

    for rec in measurement_records_all:
        gid = rec.group_id
        if gid in bf_test_groups:
            test_records.append(rec)
        elif gid in bf_val_groups:
            val_records.append(rec)
        else:
            train_records.append(rec)

    if not train_records or not val_records or not test_records:
        raise RuntimeError(
            "Leakage-safe stage-1 split became empty. This usually means the BF split and "
            "measurement split do not have enough overlapping BodyM/HF groups."
        )

    audit = {
        "strategy": "aligned_to_bf_val_test_groups",
        "train": measurement_records_audit(train_records, "train"),
        "val": measurement_records_audit(val_records, "val"),
        "test": measurement_records_audit(test_records, "test"),
        "group_overlap": {
            "train_val": len({r.group_id for r in train_records}.intersection({r.group_id for r in val_records})),
            "train_test": len({r.group_id for r in train_records}.intersection({r.group_id for r in test_records})),
            "val_test": len({r.group_id for r in val_records}.intersection({r.group_id for r in test_records})),
        },
        "locked_bf_val_groups": len(bf_val_groups),
        "locked_bf_test_groups": len(bf_test_groups),
    }
    return {
        "train_records": train_records,
        "val_records": val_records,
        "test_records": test_records,
        "audit": audit,
    }


def run_two_stage_pipeline_once(
    *,
    args,
    seed: int,
    bf_split: SplitResult,
    measurement_records_all: Sequence[MeasurementSampleRecord],
    teacher_path: Path,
    output_dir: Path,
    device,
) -> Dict[str, object]:
    ensure_dirs(output_dir)
    set_seed(seed)

    measurement_split = align_measurement_records_to_bf_split(measurement_records_all, bf_split)
    save_json(output_dir / "artifacts" / "bf_grouped_split_audit.json", bf_split.audit)
    save_json(output_dir / "artifacts" / "measurement_split_audit.json", measurement_split["audit"])

    meas_train = measurement_split["train_records"]
    meas_val = measurement_split["val_records"]
    meas_test = measurement_split["test_records"]

    measurement_normalizer = MeasurementTargetNormalizer.fit(meas_train)
    measurement_normalizer.to_json(output_dir / "artifacts" / "stage1_measurement_normalizer.json")
    measurement_bundle = make_measurement_dataloaders(
        meas_train,
        meas_val,
        meas_test,
        normalizer=measurement_normalizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment_train=args.augment_train,
    )

    stage1_model = MeasurementRegressionModel(
        in_channels=2,
        num_targets=len(MEASUREMENT_TARGET_NAMES),
        meta_features=5,
    ).to(device)
    stage1_optimizer = torch.optim.AdamW(stage1_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    stage1_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(stage1_optimizer, mode="min", patience=3, factor=0.5)
    print(f"Stage1 parameters: {count_parameters(stage1_model):,}")

    fit_stage1 = fit_measurement_model(
        model=stage1_model,
        loaders=measurement_bundle["loaders"],
        optimizer=stage1_optimizer,
        device=device,
        normalizer=measurement_normalizer,
        epochs=args.stage1_epochs,
        scheduler=stage1_scheduler,
        early_stopping_patience=args.early_stopping_patience,
    )
    if fit_stage1["best_state"] is not None:
        stage1_model.load_state_dict(fit_stage1["best_state"])
    stage1_ckpt = output_dir / "checkpoints" / "stage1_measurement_model.pt"
    torch.save(stage1_model.state_dict(), stage1_ckpt)

    stage1_test_metrics = evaluate_measurement_model(
        stage1_model,
        measurement_bundle["loaders"]["test"],
        masked_huber_loss,
        device,
        normalizer=measurement_normalizer,
    )
    y_true_meas, y_pred_meas, mask_meas = collect_measurement_predictions(
        stage1_model, measurement_bundle["loaders"]["test"], device, normalizer=measurement_normalizer
    )
    save_stage1_prediction_csv(
        output_dir / "artifacts" / "stage1_measurement_test_predictions.csv",
        meas_test,
        y_true_meas,
        y_pred_meas,
        mask_meas,
    )

    from torch.utils.data import DataLoader
    from data.measurement_datasets import TwoViewMeasurementDataset

    bf_stage2_train_records = build_end_to_end_eval_measurement_records(bf_split.train_records)
    bf_stage2_val_records = build_end_to_end_eval_measurement_records(bf_split.val_records)
    bf_stage2_test_records = build_end_to_end_eval_measurement_records(bf_split.test_records)

    def _make_stage1_loader(records):
        ds = TwoViewMeasurementDataset(records, normalizer=measurement_normalizer, augment=False)
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

    stage2_train_pack = build_stage2_frame_from_stage1_predictions(
        measurement_model=stage1_model,
        measurement_loader=_make_stage1_loader(bf_stage2_train_records),
        measurement_records=bf_stage2_train_records,
        measurement_normalizer=measurement_normalizer,
        device=device,
    )
    stage2_val_pack = build_stage2_frame_from_stage1_predictions(
        measurement_model=stage1_model,
        measurement_loader=_make_stage1_loader(bf_stage2_val_records),
        measurement_records=bf_stage2_val_records,
        measurement_normalizer=measurement_normalizer,
        device=device,
    )
    stage2_test_pack = build_stage2_frame_from_stage1_predictions(
        measurement_model=stage1_model,
        measurement_loader=_make_stage1_loader(bf_stage2_test_records),
        measurement_records=bf_stage2_test_records,
        measurement_normalizer=measurement_normalizer,
        device=device,
    )

    print("[stage2-from-stage1] train measurement overrides/clamps:", stage2_train_pack["clip_counts"])
    print("[stage2-from-stage1] val measurement overrides/clamps:", stage2_val_pack["clip_counts"])
    print("[stage2-from-stage1] test measurement overrides/clamps:", stage2_test_pack["clip_counts"])

    stage2_splits = {
        "train": stage2_train_pack["df"],
        "val": stage2_val_pack["df"],
        "test": stage2_test_pack["df"],
    }

    stage2_preprocessor = TabularPreprocessor.fit(
        stage2_splits["train"],
        feature_names=STAGE2_FEATURE_NAMES,
    )
    stage2_preprocessor.to_json(output_dir / "artifacts" / "stage2_tabular_preprocessor.json")

    stage2_bundle = make_stage2_dataloaders(
        stage2_splits,
        preprocessor=stage2_preprocessor,
        batch_size=args.tabular_batch_size,
    )

    stage2_model = BFMeasurementMLP(in_features=len(STAGE2_FEATURE_NAMES)).to(device)
    stage2_optimizer = torch.optim.AdamW(stage2_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    stage2_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(stage2_optimizer, mode="min", patience=4, factor=0.5)
    stage2_loss_fn = nn.HuberLoss(delta=1.0)
    print(f"Stage2 parameters: {count_parameters(stage2_model):,}")

    fit_stage2 = fit_tabular_regressor(
        model=stage2_model,
        loaders=stage2_bundle["loaders"],
        optimizer=stage2_optimizer,
        loss_fn=stage2_loss_fn,
        device=device,
        epochs=args.stage2_epochs,
        tolerance=args.tolerance,
        scheduler=stage2_scheduler,
        early_stopping_patience=args.early_stopping_patience,
    )
    if fit_stage2["best_state"] is not None:
        stage2_model.load_state_dict(fit_stage2["best_state"])
    stage2_ckpt = output_dir / "checkpoints" / "stage2_bf_model.pt"
    torch.save(stage2_model.state_dict(), stage2_ckpt)

    stage2_test_metrics = evaluate_tabular(
        stage2_model,
        stage2_bundle["loaders"]["test"],
        stage2_loss_fn,
        device,
        tolerance=args.tolerance,
    )
    y_true_stage2, y_pred_stage2 = collect_tabular_predictions(stage2_model, stage2_bundle["loaders"]["test"], device)
    plot_prediction_scatter(y_true_stage2, y_pred_stage2, output_dir / "figures" / "stage2_tabular")
    plot_bland_altman(y_true_stage2, y_pred_stage2, output_dir / "figures" / "stage2_tabular")
    plot_residual_histogram(y_true_stage2, y_pred_stage2, output_dir / "figures" / "stage2_tabular")
    plot_error_by_target(y_true_stage2, y_pred_stage2, output_dir / "figures" / "stage2_tabular")
    plot_tolerance_bars(y_true_stage2, y_pred_stage2, output_dir / "figures" / "stage2_tabular")

    end2end = run_end_to_end_two_stage(
        measurement_model=stage1_model,
        measurement_loader=_make_stage1_loader(bf_stage2_test_records),
        measurement_records=bf_stage2_test_records,
        measurement_normalizer=measurement_normalizer,
        stage2_model=stage2_model,
        stage2_preprocessor=stage2_preprocessor,
        device=device,
        tolerance=args.tolerance,
    )
    end2end_df = end2end["predictions_df"]
    end2end_df.to_csv(output_dir / "artifacts" / "two_stage_end_to_end_test_predictions.csv", index=False)
    plot_prediction_scatter(
        end2end_df["target_bf_percent"].to_numpy(),
        end2end_df["predicted_bf_percent"].to_numpy(),
        output_dir / "figures" / "two_stage_end_to_end",
    )
    plot_bland_altman(
        end2end_df["target_bf_percent"].to_numpy(),
        end2end_df["predicted_bf_percent"].to_numpy(),
        output_dir / "figures" / "two_stage_end_to_end",
    )
    plot_residual_histogram(
        end2end_df["target_bf_percent"].to_numpy(),
        end2end_df["predicted_bf_percent"].to_numpy(),
        output_dir / "figures" / "two_stage_end_to_end",
    )
    plot_error_by_target(
        end2end_df["target_bf_percent"].to_numpy(),
        end2end_df["predicted_bf_percent"].to_numpy(),
        output_dir / "figures" / "two_stage_end_to_end",
    )
    plot_tolerance_bars(
        end2end_df["target_bf_percent"].to_numpy(),
        end2end_df["predicted_bf_percent"].to_numpy(),
        output_dir / "figures" / "two_stage_end_to_end",
    )
    per_source_end2end = evaluate_per_source(
        bf_split.test_records,
        end2end_df["target_bf_percent"].to_numpy(),
        end2end_df["predicted_bf_percent"].to_numpy(),
        tolerance=args.tolerance,
    )
    plot_per_source_metrics(per_source_end2end, output_dir / "figures" / "two_stage_end_to_end")

    final_summary = {
        "seed": seed,
        "teacher_rf_path": str(teacher_path),
        "stage1_checkpoint": str(stage1_ckpt),
        "stage2_checkpoint": str(stage2_ckpt),
        "stage1_measurement_targets": MEASUREMENT_TARGET_NAMES,
        "stage2_feature_names": STAGE2_FEATURE_NAMES,
        "bf_split_audit": bf_split.audit,
        "measurement_split_audit": measurement_split["audit"],
        "stage1_test_metrics": stage1_test_metrics,
        "stage2_tabular_test_metrics": stage2_test_metrics,
        "end_to_end_bf_test_metrics": end2end["metrics"],
        "per_source_end_to_end_metrics": per_source_end2end,
    }
    save_json(output_dir / "artifacts" / "two_stage_pipeline_summary.json", final_summary)

    print("\n=== Two-stage pipeline summary ===")
    print(json.dumps(final_summary, indent=2))
    return final_summary


def run_grouped_cv_two_stage(
    *,
    args,
    bf_records,
    measurement_records_all,
    teacher_path: Path,
    output_dir: Path,
    device,
) -> Dict[str, object]:
    fold_payloads: List[Dict[str, object]] = []
    for fold_idx, trainval_records, test_records in iter_group_kfold_indices(
        bf_records,
        n_splits=args.cv_folds,
        seed=args.cv_seed,
    ):
        print(
            f"\n[CV] two-stage | fold {fold_idx}/{args.cv_folds} | "
            f"trainval={len(trainval_records)} | test={len(test_records)}"
        )
        inner_split = split_records_grouped(
            trainval_records,
            val_size=args.cv_val_size,
            test_size=args.cv_test_size,
            seed=args.cv_seed + fold_idx,
        )
        bf_split = SplitResult(
            train_records=inner_split.train_records,
            val_records=inner_split.val_records,
            test_records=list(test_records),
            audit=inner_split.audit,
        )
        fold_summary = run_two_stage_pipeline_once(
            args=args,
            seed=args.cv_seed + fold_idx,
            bf_split=bf_split,
            measurement_records_all=measurement_records_all,
            teacher_path=teacher_path,
            output_dir=output_dir / f"fold_{fold_idx}",
            device=device,
        )
        fold_payloads.append(
            {
                "fold": fold_idx,
                "end_to_end_bf_test_metrics": fold_summary["end_to_end_bf_test_metrics"],
                "per_source_end_to_end_metrics": fold_summary["per_source_end_to_end_metrics"],
            }
        )

    return {
        "cv_folds": args.cv_folds,
        "aggregate_end_to_end_bf_test_metrics": aggregate_metric_dicts(
            [fp["end_to_end_bf_test_metrics"] for fp in fold_payloads]
        ),
        "aggregate_per_source_end_to_end_metrics": aggregate_per_source_metric_dicts(
            [fp["per_source_end_to_end_metrics"] for fp in fold_payloads]
        ),
        "folds": fold_payloads,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the explicit two-stage pipeline: images→measurements→BF%.")
    parser.add_argument("--data_root", type=str, default="./datasets")
    parser.add_argument("--output_dir", type=str, default="./outputs_two_stage")
    parser.add_argument("--stage1_epochs", type=int, default=20)
    parser.add_argument("--stage2_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--tabular_batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed_list", type=str, default="")
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--disable_hf", action="store_true")
    parser.add_argument("--early_stopping_patience", type=int, default=7)
    parser.add_argument("--augment_train", action="store_true")
    parser.add_argument("--run_grouped_cv", action="store_true")
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--cv_seed", type=int, default=123)
    parser.add_argument("--cv_val_size", type=float, default=0.15)
    parser.add_argument("--cv_test_size", type=float, default=0.15)
    parser.add_argument("--model_agency_auto_download", action="store_true")
    parser.add_argument("--model_agency_max_images_per_subject", type=int, default=2)
    parser.add_argument("--model_agency_max_subjects", type=int, default=0)
    parser.add_argument("--model_agency_download_timeout", type=int, default=20)
    parser.add_argument("--model_agency_skip_agencies", type=str, default="")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    ensure_dirs(output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    teacher_model, teacher_path = maybe_train_teacher(data_root, output_dir)
    print(f"Teacher RF saved at: {teacher_path}")

    bf_records = build_bf_records(data_root, teacher_model, output_dir, disable_hf=args.disable_hf)
    print("\nBF record counts by source:")
    print(dict(Counter(r.source_name for r in bf_records)))
    print("\nBF group counts by source:")
    print(dict(Counter(r.source_name for r in {f"{x.source_name}::{x.subject_id}": x for x in bf_records}.values())))

    measurement_records_all = build_image_measurement_records(
        data_root,
        disable_hf=args.disable_hf,
        auto_download_model_agency=args.model_agency_auto_download,
        model_agency_max_images_per_subject=args.model_agency_max_images_per_subject,
        model_agency_max_subjects=None if args.model_agency_max_subjects <= 0 else args.model_agency_max_subjects,
        model_agency_download_timeout=args.model_agency_download_timeout,
        model_agency_skip_agencies=args.model_agency_skip_agencies,
    )

    seed_list = parse_seed_list(args.seed_list) if args.seed_list.strip() else [args.seed]
    run_summaries: List[Dict[str, object]] = []

    for seed in seed_list:
        run_dir = output_dir if len(seed_list) == 1 else output_dir / "repeated_seeds" / f"seed_{seed}"
        bf_split = split_records_grouped(bf_records, val_size=0.15, test_size=0.15, seed=seed)
        summary = run_two_stage_pipeline_once(
            args=args,
            seed=seed,
            bf_split=bf_split,
            measurement_records_all=measurement_records_all,
            teacher_path=teacher_path,
            output_dir=run_dir,
            device=device,
        )
        run_summaries.append(summary)

    repeated_seed_summary: Dict[str, object] = {"skipped": len(seed_list) <= 1}
    if len(run_summaries) > 1:
        repeated_seed_summary = {
            "seeds": seed_list,
            "aggregate_end_to_end_bf_test_metrics": aggregate_metric_dicts(
                [rs["end_to_end_bf_test_metrics"] for rs in run_summaries]
            ),
            "aggregate_per_source_end_to_end_metrics": aggregate_per_source_metric_dicts(
                [rs["per_source_end_to_end_metrics"] for rs in run_summaries]
            ),
            "runs": [
                {
                    "seed": rs["seed"],
                    "end_to_end_bf_test_metrics": rs["end_to_end_bf_test_metrics"],
                    "per_source_end_to_end_metrics": rs["per_source_end_to_end_metrics"],
                }
                for rs in run_summaries
            ],
        }
        save_json(output_dir / "artifacts" / "repeated_seed_two_stage_summary.json", repeated_seed_summary)

    grouped_cv_summary: Dict[str, object] = {"skipped": not args.run_grouped_cv}
    if args.run_grouped_cv and args.cv_folds >= 2:
        grouped_cv_summary = run_grouped_cv_two_stage(
            args=args,
            bf_records=bf_records,
            measurement_records_all=measurement_records_all,
            teacher_path=teacher_path,
            output_dir=output_dir / "grouped_cv_runs",
            device=device,
        )
        save_json(output_dir / "artifacts" / "grouped_cv_two_stage_summary.json", grouped_cv_summary)

    overall_summary = {
        "teacher_rf_path": str(teacher_path),
        "single_or_last_run_summary": run_summaries[-1],
        "repeated_seed_summary": repeated_seed_summary,
        "grouped_cv_summary": grouped_cv_summary,
    }
    save_json(output_dir / "artifacts" / "two_stage_overall_summary.json", overall_summary)


if __name__ == "__main__":
    main()