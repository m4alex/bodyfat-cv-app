from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.datasets import audit_records
from data.datasets import build_bodym_records, build_hf_records, load_bodym_dataframe
from data.pseudo_labels import load_measurement_model, pseudo_label_bodym


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit project dataset splits and target/source distributions.")
    parser.add_argument("--data_root", type=str, default="./datasets")
    parser.add_argument("--teacher_model", type=str, required=True)
    parser.add_argument("--bodym_pseudo_csv", type=str, default="./outputs/artifacts/bodym_pseudo_labels.csv")
    parser.add_argument("--out_json", type=str, default="./outputs/artifacts/dataset_audit.json")
    parser.add_argument("--disable_hf", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    teacher = load_measurement_model(args.teacher_model)
    bodym_root = data_root / "bodym"

    if not Path(args.bodym_pseudo_csv).exists():
        bodym_df = load_bodym_dataframe(bodym_root)
        pseudo_label_bodym(bodym_df, teacher, output_csv=args.bodym_pseudo_csv)

    records = []
    records.extend(build_bodym_records(bodym_root, pseudo_label_csv=args.bodym_pseudo_csv))

    if not args.disable_hf and (data_root / "hf_body_measurements").exists():
        from data.datasets import build_hf_records

        try:
            records.extend(build_hf_records(data_root / "hf_body_measurements", teacher_model=teacher))
        except Exception as e:
            print(f"HF skipped: {e}")

    summary = audit_records(records, split_name="all_records")
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved audit to {out_json}")


if __name__ == "__main__":
    main()