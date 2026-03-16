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

TEACHER_SHARED_NUMERIC_FEATURES = ["height", "weight", "bmi"]
TEACHER_SHARED_CATEGORICAL_FEATURES = ["gender"]

TARGET_ALIASES = [
    "body fat%",
    "body_fat",
    "body_fat_percent",
    "bf%",
    "bfp",
    "body fat %",
    "bodyfat",
    "dxa",
    "dexa bf%",
    "dexa body fat",
    "dxa body fat",
]

NUMERIC_FEATURE_ALIASES = {
    "age": ["age", "age (years)", "years"],
    "height": ["height", "height (cm)", "stature", "height_cm", "stature_cm"],
    "weight": ["weight", "mass", "weight (kg)", "mass (kg)", "weight_kg", "mass_kg"],
    "waist": ["waist", "waist (cm)", "waist girth", "waist_cm"],
    "hip": ["hip", "hip (cm)", "hip girth", "hip_cm"],
    "chest": ["chest", "chest girth", "chest_cm"],
    "thigh": ["thigh", "thigh girth", "thigh_cm"],
    "calf": ["calf", "calf girth", "calf_cm"],
    "wrist": ["wrist", "wrist girth", "wrist_cm"],
    "ankle": ["ankle", "ankle girth", "ankle_cm"],
    "forearm": ["forearm", "forearm girth", "forearm_cm"],
    "bicep": ["bicep", "bicep girth", "biceps", "bicep_cm", "biceps_cm"],
    "neck": ["neck", "neck_cm"],
    "abdomen": ["abdomen", "abdomen_cm", "abdominal", "abdominal_cm"],
    "knee": ["knee", "knee_cm"],
    "bmi": ["bmi", "body mass index"],
    "whr": ["whr", "waist-hip ratio", "waist–hip ratio"],
    "whtr": ["whtr", "waist-height ratio", "waist–height ratio"],
}

CATEGORICAL_FEATURE_ALIASES = {
    "gender": ["gender", "sex", "sex_code"],
}


@dataclass
class MeasurementModelArtifacts:
    feature_columns: List[str]
    target_column: str
    model_path: Path
    metrics: Dict[str, float]


def _normalize_col(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
        .replace("%", " %")
    )


def resolve_column(df: pd.DataFrame, aliases: Sequence[str]) -> str | None:
    normalized = {_normalize_col(c): c for c in df.columns}
    for alias in aliases:
        key = _normalize_col(alias)
        if key in normalized:
            return normalized[key]
    return None


def resolve_target_column(df: pd.DataFrame) -> str:
    col = resolve_column(df, TARGET_ALIASES)
    if col is None:
        raise ValueError(f"Could not find body-fat target column in columns: {list(df.columns)}")
    return col

def _coalesce_duplicate_columns(df: pd.DataFrame, col_name: str) -> pd.Series:
    """
    Return a single Series even if df contains duplicate columns with the same name.
    If duplicates exist, take the first non-null value across them row-wise.
    """
    obj = df.loc[:, col_name]

    if isinstance(obj, pd.Series):
        return obj.copy()

    # Duplicate column names -> obj is a DataFrame
    if obj.shape[1] == 1:
        return obj.iloc[:, 0].copy()

    return obj.bfill(axis=1).iloc[:, 0].copy()


def _get_numeric_series(df: pd.DataFrame, col_name: str) -> pd.Series:
    s = _coalesce_duplicate_columns(df, col_name)
    return pd.to_numeric(s, errors="coerce")


def _get_text_series(df: pd.DataFrame, col_name: str) -> pd.Series:
    s = _coalesce_duplicate_columns(df, col_name)
    return s.astype(str)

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
    """
    Normalize known source-specific units into:
    - height: centimeters
    - weight: kilograms
    """
    if "__source__" not in work.columns:
        return work

    source = work["__source__"].astype(str)

    if "height" in work.columns:
        inches_mask = source.eq("bodyfat_kaggle") & work["height"].notna()
        work.loc[inches_mask, "height"] = work.loc[inches_mask, "height"] * 2.54

    if "weight" in work.columns:
        pounds_mask = source.eq("bodyfat_kaggle") & work["weight"].notna()
        work.loc[pounds_mask, "weight"] = work.loc[pounds_mask, "weight"] * 0.45359237

    return work


def build_standardized_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    standardized = pd.DataFrame(index=df.index)

    if "__source__" in df.columns:
        standardized["__source__"] = _coalesce_duplicate_columns(df, "__source__").astype(str)

    for canonical, aliases in NUMERIC_FEATURE_ALIASES.items():
        col = resolve_column(df, aliases)
        if col is not None:
            standardized[canonical] = _get_numeric_series(df, col)

    for canonical, aliases in CATEGORICAL_FEATURE_ALIASES.items():
        col = resolve_column(df, aliases)
        if col is not None:
            standardized[canonical] = _coalesce_duplicate_columns(df, col)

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

        if "whr" not in standardized.columns:
            standardized["whr"] = whr_calc
        else:
            standardized["whr"] = pd.to_numeric(standardized["whr"], errors="coerce").fillna(whr_calc)

    if "waist" in standardized.columns and "height" in standardized.columns:
        waist = pd.to_numeric(standardized["waist"], errors="coerce")
        height = pd.to_numeric(standardized["height"], errors="coerce")
        valid = height > 0

        whtr_calc = pd.Series(np.nan, index=standardized.index, dtype=np.float32)
        whtr_calc.loc[valid] = (waist.loc[valid] / height.loc[valid]).astype(np.float32)

        if "whtr" not in standardized.columns:
            standardized["whtr"] = whtr_calc
        else:
            standardized["whtr"] = pd.to_numeric(standardized["whtr"], errors="coerce").fillna(whtr_calc)

    if "gender" in standardized.columns:
        standardized["gender"] = _standardize_gender(standardized["gender"])

    return standardized


def build_standardized_target_series(df: pd.DataFrame) -> pd.Series:
    target_col = resolve_target_column(df)
    y = pd.to_numeric(_coalesce_duplicate_columns(df, target_col), errors="coerce")
    return y.rename("body_fat_percent")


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
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocess", pre),
        ("model", reg),
    ])


def _filter_feature_columns_by_observed_values(
    df: pd.DataFrame,
    columns: Sequence[str],
) -> tuple[list[str], list[str]]:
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

def train_measurement_to_bf_model(
    df: pd.DataFrame,
    output_dir: str | Path,
    random_state: int = 42,
) -> MeasurementModelArtifacts:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _print_duplicate_columns(df, "teacher_training_df")

    work = build_standardized_feature_frame(df)
    if work.empty:
        raise ValueError("No standardized feature columns could be built from the training dataframe.")

    y = build_standardized_target_series(df)
    work["body_fat_percent"] = y
    work = work.dropna(subset=["body_fat_percent"]).copy()

    if "__source__" in work.columns:
        work = work.drop(columns=["__source__"])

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

    pipeline = build_measurement_to_bf_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        random_state=random_state,
    )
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


def pseudo_label_tabular_dataframe(
    df: pd.DataFrame,
    model: Pipeline,
    min_observed_features: int = 2,
) -> pd.DataFrame:
    feature_frame = build_standardized_feature_frame(df)

    required_cols = _get_model_feature_columns(model)

    aligned = pd.DataFrame(index=feature_frame.index)
    for col in required_cols:
        if col in feature_frame.columns:
            aligned[col] = feature_frame[col]
        else:
            aligned[col] = np.nan

    observed_counts = aligned.notna().sum(axis=1)
    valid_mask = observed_counts >= min_observed_features

    if int(valid_mask.sum()) == 0:
        raise ValueError(
            "Pseudo-labeling failed: no rows had enough observed teacher features "
            f"(required >= {min_observed_features}, available columns={required_cols})."
        )

    if int(valid_mask.sum()) < len(valid_mask):
        dropped = int((~valid_mask).sum())
        kept = int(valid_mask.sum())
        print(
            f"Pseudo-labeling: dropped {dropped} row(s) with fewer than "
            f"{min_observed_features} observed teacher features; kept {kept} row(s)."
        )

    preds = model.predict(aligned.loc[valid_mask])

    out = df.loc[valid_mask].copy()
    out["pseudo_bf_percent"] = preds.astype(np.float32)
    return out

def pseudo_label_bodym(
    bodym_df: pd.DataFrame,
    model: Pipeline,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    out = pseudo_label_tabular_dataframe(bodym_df, model, min_observed_features=2)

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

    return out


def pseudo_label_hf(
    hf_df: pd.DataFrame,
    model: Pipeline,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    out = pseudo_label_tabular_dataframe(hf_df, model, min_observed_features=2)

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

    return out


def load_openicpsr_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    candidates = list((root / "openicpsr_digital_images" / "raw").rglob("SixPreds.csv"))
    candidates += list((root / "openicpsr_digital_images" / "raw").rglob("data_for_correlations.xlsx"))
    if not candidates:
        raise FileNotFoundError("Could not find openICPSR files under datasets/openicpsr_digital_images/raw")

    path = candidates[0]
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    df = df.copy()
    df["__source__"] = "openicpsr"
    return df


def load_bodyfat_kaggle_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root) / "bodyfat_kaggle"
    csvs = list(root.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError("Could not find bodyfat_kaggle CSV under datasets/bodyfat_kaggle")

    df = pd.read_csv(csvs[0])
    df = df.copy()
    df["__source__"] = "bodyfat_kaggle"
    return df


def build_teacher_training_frame(data_root: str | Path) -> pd.DataFrame:
    data_root = Path(data_root)
    parts: List[pd.DataFrame] = []

    try:
        parts.append(load_bodyfat_kaggle_dataframe(data_root))
    except FileNotFoundError:
        pass

    try:
        parts.append(load_openicpsr_dataframe(data_root))
    except FileNotFoundError:
        pass

    if not parts:
        raise FileNotFoundError(
            "No teacher-training datasets found. Expected at least one of: "
            "datasets/bodyfat_kaggle or datasets/openicpsr_digital_images/raw"
        )

    merged = pd.concat(parts, ignore_index=True, sort=False)
    return merged
