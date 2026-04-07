from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEACHER_SHARED_NUMERIC_FEATURES = [
    "age",
    "height",
    "weight",
    "bmi",
    "neck",
    "chest",
    "abdomen",
    "waist",
    "hip",
    "thigh",
    "knee",
    "ankle",
    "forearm",
    "bicep",
    "wrist",
    "whr",
    "whtr",
]
TEACHER_SHARED_CATEGORICAL_FEATURES = ["gender"]

TARGET_ALIASES = [
    "body fat%",
    "body fat %",
    "body_fat",
    "body_fat_percent",
    "bodyfat",
    "bf%",
    "bfp",
    "%fat",
    "fat",
    "brozek",
    "dexa bf%",
    "dexa bf %",
    "dexa body fat",
    "dxa body fat",
    "dxa",
]

NUMERIC_FEATURE_ALIASES = {
    "age": ["age", "age (years)", "years"],
    "height": ["height", "height (cm)", "height_cm", "height.cm", "stature", "stature_cm", "totalheight"],
    "weight": ["weight", "weight (kg)", "weight_kg", "weight.kg", "w.kg", "w kg", "mass", "mass (kg)", "mass_kg", "weight guess"],
    "waist": ["waist", "waist (cm)", "waist_cm", "waist girth", "waist width", "waist circum tape measure", "narrow waist tape measure", "front waist tape measure", "horizontal waist tape measure", "pants waist tape measure", "narrow waist", "waist at 50 %"],
    "hip": ["hip", "hips", "hip (cm)", "hip_cm", "hips_cm", "hips (cm)", "hip girth", "hip circum tape measure", "seat circum tape measure", "front hip tape measure"],
    "chest": ["chest", "chest (cm)", "chest_cm", "chest girth", "bust", "bust_cm", "chestwidth", "chest width", "chest bust circum tape measure", "axilla chest circumference tape measure", "bust girth with drop tape measure", "hinged bust circumference", "hinged upper bust circumference", "underbust circum tape measure"],
    "thigh": ["thigh", "thigh (cm)", "thigh_cm", "thigh girth", "thigh circumference left", "thigh circumference right", "midthigh circumference left", "midthigh circumference right"],
    "calf": ["calf", "calf (cm)", "calf_cm", "calf girth"],
    "wrist": ["wrist", "wrist (cm)", "wrist_cm", "wrist girth", "wrist circumference left", "wrist circumference right"],
    "ankle": ["ankle", "ankle (cm)", "ankle_cm", "ankle girth", "ankle circumference left", "ankle circumference right"],
    "forearm": ["forearm", "forearm (cm)", "forearm_cm", "forearm girth", "forearm circumference left", "forearm circumference right"],
    "bicep": ["bicep", "biceps", "bicep (cm)", "bicep_cm", "biceps_cm", "bicep girth", "bicep circumference left", "bicep circumference right"],
    "neck": ["neck", "neck (cm)", "neck_cm", "neck circumference", "collar circumference"],
    "abdomen": ["abdomen", "abdomen (cm)", "abdomen_cm", "abdominal", "abdominal_cm", "abdom", "belly", "abdomen circum tape measure", "stomach fp circum tape measure", "stomach max circum tape measure"],
    "knee": ["knee", "knee (cm)", "knee_cm"],
    "bmi": ["bmi", "body mass index", "bmi.1"],
    "whr": ["whr", "waist-hip ratio", "waist–hip ratio"],
    "whtr": ["whtr", "waist-height ratio", "waist–height ratio"],
}

CATEGORICAL_FEATURE_ALIASES = {
    "gender": ["gender", "sex", "sex_code", "genderm1f2", "\ufeffGenderM1F2"],
}


@dataclass
class MeasurementModelArtifacts:
    feature_columns: List[str]
    target_column: str
    model_path: Path
    metrics: Dict[str, float]


@dataclass
class PseudoLabelFilterConfig:
    min_observed_features: int = 3
    min_nonmissing_ratio: float = 0.35
    plausible_bf_min: float = 2.0
    plausible_bf_max: float = 65.0


def _normalize_col(name: str) -> str:
    s = str(name).replace("\ufeff", "").strip().lower()
    for old, new in [
        ("_", " "),
        ("-", " "),
        (".", " "),
        ("/", " "),
        ("%", " %"),
        ("(", " "),
        (")", " "),
        ("[", " "),
        ("]", " "),
        (":", " "),
        (";", " "),
        (",", " "),
    ]:
        s = s.replace(old, new)
    return " ".join(s.split())


def resolve_columns(df: pd.DataFrame, aliases: Sequence[str]) -> list[str]:
    normalized_df_cols = [(_normalize_col(c), c) for c in df.columns]
    out: list[str] = []
    seen: set[str] = set()

    for alias in aliases:
        alias_norm = _normalize_col(alias)
        for norm_col, col in normalized_df_cols:
            if norm_col == alias_norm and col not in seen:
                out.append(col)
                seen.add(col)
    return out


def resolve_column(df: pd.DataFrame, aliases: Sequence[str]) -> str | None:
    cols = resolve_columns(df, aliases)
    return cols[0] if cols else None


def resolve_target_column(df: pd.DataFrame) -> str:
    col = resolve_column(df, TARGET_ALIASES)
    if col is None:
        raise ValueError(f"Could not find body-fat target column in columns: {list(df.columns)}")
    return col


def _coalesce_duplicate_columns(df: pd.DataFrame, col_name: str) -> pd.Series:
    obj = df.loc[:, col_name]
    if isinstance(obj, pd.Series):
        return obj.copy()
    if obj.shape[1] == 1:
        return obj.iloc[:, 0].copy()
    return obj.bfill(axis=1).iloc[:, 0].copy()


def _get_numeric_series(df: pd.DataFrame, col_name: str) -> pd.Series:
    s = _coalesce_duplicate_columns(df, col_name)
    return pd.to_numeric(s, errors="coerce")


def _clean_text_series(series: pd.Series) -> pd.Series:
    def _clean(v):
        if pd.isna(v):
            return np.nan
        s = str(v).replace("\ufeff", "").strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return np.nan
        return s

    return series.map(_clean)


def _coalesce_alias_series(
    df: pd.DataFrame,
    aliases: Sequence[str],
    numeric: bool,
) -> pd.Series:
    cols = resolve_columns(df, aliases)
    if not cols:
        if numeric:
            return pd.Series(np.nan, index=df.index, dtype=np.float32)
        return pd.Series(np.nan, index=df.index, dtype=object)

    series_list: list[pd.Series] = []
    for col in cols:
        if numeric:
            series_list.append(_get_numeric_series(df, col))
        else:
            series_list.append(_clean_text_series(_coalesce_duplicate_columns(df, col)))

    out = series_list[0].copy()
    for s in series_list[1:]:
        out = out.combine_first(s)
    return out


def _coalesce_numeric_aliases(df: pd.DataFrame, aliases: Sequence[str]) -> pd.Series:
    return _coalesce_alias_series(df, aliases, numeric=True)


def _coalesce_text_aliases(df: pd.DataFrame, aliases: Sequence[str]) -> pd.Series:
    return _coalesce_alias_series(df, aliases, numeric=False)


def _standardize_gender(series: pd.Series) -> pd.Series:
    def _map_value(v):
        s = str(v).strip().lower()
        if s in {"1", "m", "male", "man"}:
            return "male"
        if s in {"2", "f", "female", "woman", "0"}:
            return "female"
        return s if s and s != "nan" else np.nan

    return series.map(_map_value)


def _convert_units_by_source(work: pd.DataFrame) -> pd.DataFrame:
    if "__source__" not in work.columns:
        return work

    source = work["__source__"].astype(str).str.strip()

    inch_height_sources = {
        "bodyfat_kaggle",
        "bodyfat_csv_local",
        "tombutton_body_measurements",
    }
    meter_height_sources = {
        "bodyfat_extended_kaggle",
    }
    pound_weight_sources = {
        "bodyfat_kaggle",
        "bodyfat_csv_local",
        "tombutton_body_measurements",
    }
    inch_circumference_sources = {
        "bodyfat_kaggle",
        "bodyfat_csv_local",
        "tombutton_body_measurements",
    }

    def _multiply_where(
        col: str,
        mask: pd.Series,
        factor: float,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> None:
        if col not in work.columns:
            return
        vals = pd.to_numeric(work[col], errors="coerce")
        cond = mask & vals.notna()
        if min_value is not None:
            cond &= vals >= min_value
        if max_value is not None:
            cond &= vals <= max_value
        if int(cond.sum()) > 0:
            work.loc[cond, col] = vals.loc[cond] * factor

    _multiply_where("height", source.isin(inch_height_sources), 2.54, min_value=20.0, max_value=120.0)
    _multiply_where("height", source.isin(meter_height_sources), 100.0, min_value=0.5, max_value=3.0)
    _multiply_where("weight", source.isin(pound_weight_sources), 0.45359237, min_value=60.0, max_value=700.0)

    for col in ["waist", "hip", "chest", "thigh", "knee", "ankle", "forearm", "bicep", "wrist", "neck", "abdomen"]:
        _multiply_where(col, source.isin(inch_circumference_sources), 2.54, min_value=5.0, max_value=120.0)

    return work


def build_standardized_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    standardized = pd.DataFrame(index=df.index)

    if "__source__" in df.columns:
        src = _clean_text_series(_coalesce_duplicate_columns(df, "__source__"))
        standardized["__source__"] = src.fillna("unknown").astype(str)

    for canonical, aliases in NUMERIC_FEATURE_ALIASES.items():
        s = _coalesce_numeric_aliases(df, aliases)
        if s.notna().any():
            standardized[canonical] = s

    for canonical, aliases in CATEGORICAL_FEATURE_ALIASES.items():
        s = _coalesce_text_aliases(df, aliases)
        if s.notna().any():
            standardized[canonical] = s

    standardized = _convert_units_by_source(standardized)

    if "height" in standardized.columns and "weight" in standardized.columns:
        h_m = pd.to_numeric(standardized["height"], errors="coerce") / 100.0
        w_kg = pd.to_numeric(standardized["weight"], errors="coerce")
        valid = h_m > 0
        bmi_calc = pd.Series(np.nan, index=standardized.index, dtype=np.float32)
        bmi_calc.loc[valid] = (w_kg.loc[valid] / (h_m.loc[valid] ** 2)).astype(np.float32)
        if "bmi" not in standardized.columns:
            standardized["bmi"] = bmi_calc
        else:
            standardized["bmi"] = pd.to_numeric(standardized["bmi"], errors="coerce").fillna(bmi_calc)

    if "waist" in standardized.columns and "hip" in standardized.columns:
        waist = pd.to_numeric(standardized["waist"], errors="coerce")
        hip = pd.to_numeric(standardized["hip"], errors="coerce")
        valid = hip > 0
        whr_calc = pd.Series(np.nan, index=standardized.index, dtype=np.float32)
        whr_calc.loc[valid] = (waist.loc[valid] / hip.loc[valid]).astype(np.float32)
        standardized["whr"] = pd.to_numeric(standardized.get("whr"), errors="coerce").fillna(whr_calc) if "whr" in standardized.columns else whr_calc

    if "waist" in standardized.columns and "height" in standardized.columns:
        waist = pd.to_numeric(standardized["waist"], errors="coerce")
        height = pd.to_numeric(standardized["height"], errors="coerce")
        valid = height > 0
        whtr_calc = pd.Series(np.nan, index=standardized.index, dtype=np.float32)
        whtr_calc.loc[valid] = (waist.loc[valid] / height.loc[valid]).astype(np.float32)
        standardized["whtr"] = pd.to_numeric(standardized.get("whtr"), errors="coerce").fillna(whtr_calc) if "whtr" in standardized.columns else whtr_calc

    if "gender" in standardized.columns:
        standardized["gender"] = _standardize_gender(standardized["gender"])

    if "__source__" in standardized.columns:
        standardized["source_dataset"] = standardized["__source__"].astype(str)
    else:
        standardized["source_dataset"] = pd.Series(["unknown"] * len(standardized), index=standardized.index).astype(str)

    return standardized


def build_standardized_target_series(df: pd.DataFrame) -> pd.Series:
    y = _coalesce_numeric_aliases(df, TARGET_ALIASES).rename("body_fat_percent")
    if not y.notna().any():
        raise ValueError(f"Could not find body-fat target column in columns: {list(df.columns)}")
    return y

def build_measurement_to_bf_pipeline(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    random_state: int = 42,
) -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, list(numeric_cols)))
    if categorical_cols:
        transformers.append(("cat", cat_pipe, list(categorical_cols)))
    if not transformers:
        raise ValueError("No usable numeric or categorical features were available for teacher training.")
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    reg = RandomForestRegressor(
        n_estimators=600,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([
        ("preprocess", pre),
        ("model", reg),
    ])


def _filter_feature_columns_by_observed_values(df: pd.DataFrame, columns: Sequence[str]) -> tuple[list[str], list[str]]:
    kept: list[str] = []
    dropped: list[str] = []
    for col in columns:
        if col not in df.columns:
            dropped.append(col)
            continue
        if df[col].notna().any():
            kept.append(col)
        else:
            dropped.append(col)
    return kept, dropped


def _get_model_feature_columns(model: Pipeline) -> list[str]:
    pre = model.named_steps["preprocess"]
    cols: list[str] = []
    for _, _, transformer_cols in pre.transformers:
        if transformer_cols is None:
            continue
        if isinstance(transformer_cols, str):
            cols.append(transformer_cols)
        else:
            cols.extend(list(transformer_cols))
    return cols

def inspect_feature_overlap(df: pd.DataFrame, model: Pipeline) -> dict:
    feature_frame = build_standardized_feature_frame(df)
    required_cols = _get_model_feature_columns(model)
    real_required_cols = [c for c in required_cols if c != "source_dataset"]
    overlap_cols = [c for c in real_required_cols if c in feature_frame.columns]
    nonnull_overlap_counts = {
        c: int(feature_frame[c].notna().sum())
        for c in overlap_cols
    }
    return {
        "required_cols": required_cols,
        "real_required_cols": real_required_cols,
        "overlap_cols": overlap_cols,
        "nonnull_overlap_counts": nonnull_overlap_counts,
    }    

def validate_pseudo_labels(
    df: pd.DataFrame,
    label_col: str = "pseudo_bf_percent",
    min_unique: int = 5,
    min_std: float = 0.5,
    dataset_name: str = "dataset",
) -> None:
    if label_col not in df.columns:
        raise ValueError(f"{dataset_name}: missing pseudo-label column '{label_col}'.")
    vals = pd.to_numeric(df[label_col], errors="coerce").dropna()
    if len(vals) == 0:
        raise ValueError(f"{dataset_name}: pseudo-label generation produced no valid values.")
    nunique = int(vals.nunique())
    std = float(vals.std())
    vmin = float(vals.min())
    vmax = float(vals.max())
    if nunique < min_unique or std < min_std:
        raise ValueError(
            f"{dataset_name}: pseudo labels collapsed "
            f"(n={len(vals)}, nunique={nunique}, std={std:.6f}, min={vmin:.6f}, max={vmax:.6f})."
        )


def _print_duplicate_columns(df: pd.DataFrame, name: str = "df") -> None:
    dupes = df.columns[df.columns.duplicated()].tolist()
    if dupes:
        print(f"{name} duplicate columns detected: {dupes}")


def _deduplicate_standardized_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["body_fat_percent", "age", "height", "weight", "bmi", "neck", "chest", "abdomen", "waist", "hip", "thigh", "knee", "ankle", "forearm", "bicep", "wrist", "gender"] if c in df.columns]
    if not cols:
        return df
    before = len(df)
    df = df.drop_duplicates(subset=cols).reset_index(drop=True)
    after = len(df)
    if after < before:
        print(f"Teacher training deduplication removed {before - after} duplicate row(s).")
    return df


def train_measurement_to_bf_model(df: pd.DataFrame, output_dir: str | Path, random_state: int = 42) -> MeasurementModelArtifacts:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _print_duplicate_columns(df, "teacher_training_df")

    work = build_standardized_feature_frame(df)
    if work.empty:
        raise ValueError("No standardized feature columns could be built from the training dataframe.")
    y = build_standardized_target_series(df)
    work["body_fat_percent"] = y
    work = work.dropna(subset=["body_fat_percent"]).copy()
    work = _deduplicate_standardized_training_rows(work)

    candidate_numeric = [c for c in TEACHER_SHARED_NUMERIC_FEATURES if c in work.columns]
    candidate_categorical = [c for c in TEACHER_SHARED_CATEGORICAL_FEATURES if c in work.columns]
    numeric_cols, dropped_numeric = _filter_feature_columns_by_observed_values(work, candidate_numeric)
    categorical_cols, dropped_categorical = _filter_feature_columns_by_observed_values(work, candidate_categorical)
    feature_cols = numeric_cols + categorical_cols
    if not feature_cols:
        raise ValueError("No usable teacher-model features remained after removing all-empty columns.")

    if dropped_numeric or dropped_categorical:
        print("Dropped all-empty teacher features:")
        if dropped_numeric:
            print("  numeric:", dropped_numeric)
        if dropped_categorical:
            print("  categorical:", dropped_categorical)

    X_train, X_val, y_train, y_val = train_test_split(
        work[feature_cols],
        work["body_fat_percent"],
        test_size=0.2,
        random_state=random_state,
    )

    pipeline = build_measurement_to_bf_pipeline(numeric_cols=numeric_cols, categorical_cols=categorical_cols, random_state=random_state)
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_val)

    rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
    metrics = {
        "mae": float(mean_absolute_error(y_val, pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_val, pred)),
        "n_train": float(len(X_train)),
        "n_val": float(len(X_val)),
    }

    model_path = output_dir / "measurement_to_bf.joblib"
    joblib.dump(pipeline, model_path)

    metadata = {
        "feature_columns": feature_cols,
        "target_column": "body_fat_percent",
        "metrics": metrics,
    }
    with open(output_dir / "measurement_to_bf_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return MeasurementModelArtifacts(
        feature_columns=feature_cols,
        target_column="body_fat_percent",
        model_path=model_path,
        metrics=metrics,
    )


def load_measurement_model(path: str | Path) -> Pipeline:
    return joblib.load(path)


def predict_bodyfat_from_tabular_dataframe(df: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    feature_frame = build_standardized_feature_frame(df)
    required_cols = _get_model_feature_columns(model)

    aligned = pd.DataFrame(index=feature_frame.index)
    for col in required_cols:
        if col in feature_frame.columns:
            aligned[col] = feature_frame[col]
        else:
            aligned[col] = np.nan

    preds = model.predict(aligned)
    out = df.copy()
    out["predicted_body_fat_percent"] = preds.astype(np.float32)
    return out

def pseudo_label_tabular_dataframe(
    df: pd.DataFrame,
    model: Pipeline,
    filter_cfg: PseudoLabelFilterConfig | None = None,
) -> pd.DataFrame:
    filter_cfg = filter_cfg or PseudoLabelFilterConfig()
    feature_frame = build_standardized_feature_frame(df)
    required_cols = _get_model_feature_columns(model)

    aligned = pd.DataFrame(index=feature_frame.index)
    for col in required_cols:
        aligned[col] = feature_frame[col] if col in feature_frame.columns else np.nan

    debug_overlap = inspect_feature_overlap(df, model)

    real_feature_cols = [c for c in aligned.columns if c != "source_dataset"]
    if not real_feature_cols:
        raise ValueError("Pseudo-labeling failed: teacher model has no real feature columns.")

    observed_counts = aligned[real_feature_cols].notna().sum(axis=1)
    nonmissing_ratio = observed_counts / max(len(real_feature_cols), 1)

    strict_mask = (
        (observed_counts >= filter_cfg.min_observed_features)
        & (nonmissing_ratio >= filter_cfg.min_nonmissing_ratio)
    )
    valid_mask = strict_mask

    if int(valid_mask.sum()) == 0:
        fallback_min_features = 2 if len(real_feature_cols) >= 2 else 1
        fallback_mask = observed_counts >= fallback_min_features

        if int(fallback_mask.sum()) == 0:
            raise ValueError(
                "Pseudo-labeling failed: no rows had enough observed teacher features. "
                f"strict_min_features={filter_cfg.min_observed_features}, "
                f"strict_min_ratio={filter_cfg.min_nonmissing_ratio}, "
                f"rows_with_>=1_real_feature={int((observed_counts >= 1).sum())}, "
                f"rows_with_>=2_real_features={int((observed_counts >= 2).sum())}, "
                f"teacher_features={required_cols}, "
                f"overlap_cols={debug_overlap['overlap_cols']}, "
                f"nonnull_overlap_counts={debug_overlap['nonnull_overlap_counts']}"
            )

        print(
            "Pseudo-labeling warning: strict filter removed all rows. "
            f"Relaxing to >= {fallback_min_features} real observed feature(s) "
            "and disabling the non-missing ratio check for this dataset."
        )
        valid_mask = fallback_mask

    if int(valid_mask.sum()) < len(valid_mask):
        dropped = int((~valid_mask).sum())
        kept = int(valid_mask.sum())
        print(
            f"Pseudo-labeling: dropped {dropped} row(s) with too few observed teacher features; kept {kept} row(s)."
        )

    preds = model.predict(aligned.loc[valid_mask])

    out = df.loc[valid_mask].copy()
    out["pseudo_bf_percent"] = preds.astype(np.float32)
    out["pseudo_observed_feature_count"] = observed_counts.loc[valid_mask].astype(int).values
    out["pseudo_nonmissing_ratio"] = nonmissing_ratio.loc[valid_mask].astype(np.float32).values

    bf_mask = out["pseudo_bf_percent"].between(
        filter_cfg.plausible_bf_min,
        filter_cfg.plausible_bf_max,
    )
    if int((~bf_mask).sum()) > 0:
        print(f"Pseudo-labeling: removed {int((~bf_mask).sum())} row(s) outside plausible BF range.")
    out = out.loc[bf_mask].copy()
    return out

def summarize_pseudo_labels(df: pd.DataFrame, dataset_name: str) -> Dict[str, object]:
    vals = pd.to_numeric(df["pseudo_bf_percent"], errors="coerce").dropna()
    rounded = np.round(vals, 1)
    return {
        "dataset": dataset_name,
        "count": int(len(vals)),
        "mean": float(vals.mean()) if len(vals) else None,
        "std": float(vals.std(ddof=0)) if len(vals) else None,
        "min": float(vals.min()) if len(vals) else None,
        "max": float(vals.max()) if len(vals) else None,
        "unique_rounded_values": sorted({float(v) for v in rounded.tolist()})[:200],
    }


def write_pseudo_label_summary(summary: Dict[str, object], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_path


def pseudo_label_bodym(
    bodym_df: pd.DataFrame,
    model: Pipeline,
    output_csv: str | Path | None = None,
    summary_json: str | Path | None = None,
) -> pd.DataFrame:
    out = pseudo_label_tabular_dataframe(
        bodym_df,
        model,
        filter_cfg=PseudoLabelFilterConfig(
            min_observed_features=2,
            min_nonmissing_ratio=0.0,
        ),
    )

    validate_pseudo_labels(
        out,
        label_col="pseudo_bf_percent",
        min_unique=5,
        min_std=0.5,
        dataset_name="BodyM",
    )

    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_csv, index=False)

    if summary_json is not None:
        write_pseudo_label_summary(summarize_pseudo_labels(out, "BodyM"), summary_json)

    return out

def pseudo_label_hf(
    hf_df: pd.DataFrame,
    model: Pipeline,
    output_csv: str | Path | None = None,
    summary_json: str | Path | None = None,
) -> pd.DataFrame:
    out = pseudo_label_tabular_dataframe(
        hf_df,
        model,
        filter_cfg=PseudoLabelFilterConfig(
            min_observed_features=2,
            min_nonmissing_ratio=0.0,
        ),
    )

    validate_pseudo_labels(
        out,
        label_col="pseudo_bf_percent",
        min_unique=5,
        min_std=0.5,
        dataset_name="HF body measurements",
    )

    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_csv, index=False)

    if summary_json is not None:
        write_pseudo_label_summary(summarize_pseudo_labels(out, "HF body measurements"), summary_json)

    return out

def _read_first_matching_table(root: Path, patterns: Sequence[str]) -> Path:
    for pattern in patterns:
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No matching table found under {root} for patterns={patterns}")




def _read_csv_flexible(path: Path) -> pd.DataFrame:
    attempts = [
        {"sep": ",", "engine": "c"},
        {"sep": None, "engine": "python"},
        {"sep": ",", "engine": "python", "on_bad_lines": "skip"},
        {"sep": ";", "engine": "python", "on_bad_lines": "skip"},
        {"delim_whitespace": True, "engine": "python", "on_bad_lines": "skip"},
    ]

    errors = []
    best_df = None
    best_score = -1

    for kwargs in attempts:
        try:
            df = pd.read_csv(path, **kwargs)
            if df is None or df.empty:
                score = 0
            else:
                score = int(df.shape[0] > 0) + int(df.shape[1] >= 4)
            if score > best_score:
                best_df = df
                best_score = score
        except Exception as e:
            errors.append(f"{kwargs} -> {e}")

    if best_df is None:
        raise ValueError(
            f"Could not parse CSV/TXT table at {path}. Attempts:\n" + "\n".join(errors)
        )

    return best_df

def _load_table_mark_source(path: Path, source_name: str) -> pd.DataFrame:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        df = _read_csv_flexible(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix in {".txt", ".dat"}:
        try:
            df = pd.read_csv(path, delim_whitespace=True)
        except Exception:
            df = _read_csv_flexible(path)
    else:
        raise ValueError(f"Unsupported table format for teacher dataset: {path}")

    df = df.copy()
    df["__source__"] = source_name
    return df

def load_openicpsr_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "openicpsr_digital_images" / "raw"
    path = _read_first_matching_table(root, ["SixPreds.csv", "data_for_correlations.xlsx", "*.csv", "*.xlsx"])
    return _load_table_mark_source(path, "openicpsr")


def load_bodyfat_kaggle_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "bodyfat_kaggle"
    path = _read_first_matching_table(root, ["*.csv"])
    return _load_table_mark_source(path, "bodyfat_kaggle")


def load_bodyfat_extended_kaggle_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "bodyfat_extended_kaggle"
    path = _read_first_matching_table(root, ["*.csv"])
    return _load_table_mark_source(path, "bodyfat_extended_kaggle")


def load_bodyfat_csv_local_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "bodyfat_csv_local"
    path = _read_first_matching_table(root, ["bodyfat.csv", "*.csv"])
    return _load_table_mark_source(path, "bodyfat_csv_local")


def load_tombutton_body_measurements_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "tombutton_body_measurements"
    path = _read_first_matching_table(root, ["*.csv"])
    return _load_table_mark_source(path, "tombutton_body_measurements")


def load_figshare_new_body_fat_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "figshare_new_body_fat"
    path = _read_first_matching_table(root, ["*.csv", "*.xlsx"])
    return _load_table_mark_source(path, "figshare_new_body_fat")


def load_minitab_bodyfat_percentage_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "minitab_bodyfat_percentage"
    path = _read_first_matching_table(root, ["*.csv", "*.xlsx", "*.txt"])
    return _load_table_mark_source(path, "minitab_bodyfat_percentage")


def build_teacher_training_frame(data_root: str | Path) -> pd.DataFrame:
    data_root = Path(data_root)
    loaders = [
        load_bodyfat_kaggle_dataframe,
        load_bodyfat_extended_kaggle_dataframe,
        load_bodyfat_csv_local_dataframe,
        load_openicpsr_dataframe,
        load_tombutton_body_measurements_dataframe,
        load_figshare_new_body_fat_dataframe,
        load_minitab_bodyfat_percentage_dataframe,
    ]
    parts: List[pd.DataFrame] = []
    used_sources: List[str] = []
    for loader in loaders:
        try:
            part = loader(data_root)
            parts.append(part)
            used_sources.append(part["__source__"].iloc[0])
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"Teacher dataset skipped for {loader.__name__}: {e}")
    if not parts:
        raise FileNotFoundError(
            "No teacher-training datasets found. Expected at least one teacher tabular dataset under datasets/."
        )
    merged = pd.concat(parts, ignore_index=True, sort=False)
    print("Teacher training sources:", ", ".join(used_sources))
    return merged