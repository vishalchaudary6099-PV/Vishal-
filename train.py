"""Standalone script to verify the dataset, train models, and save joblib artifacts."""

from pathlib import Path

from src.modeling import (
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_DATA_PATH,
    FEATURE_COLS,
    TARGET_COL,
    load_dataset,
    train_and_save,
)

# Reference summary statistics from Student_Performance_Dataset_(1)-y18jwn.pdf
PDF_EXPECTED_MEANS = {
    "study_hours": 3.89,
    "attendance_pct": 80.40,
    "previous_gpa": 7.56,
    "sleep_hours": 6.99,
    "assignments_pct": 79.70,
    "final_score": 75.98,
}


def main() -> None:
    df = load_dataset(DEFAULT_DATA_PATH)
    print(f"Loaded {len(df)} records from {DEFAULT_DATA_PATH}")

    print("\nVerifying means against PDF summary table:")
    for col in FEATURE_COLS + [TARGET_COL]:
        actual = round(float(df[col].mean()), 2)
        expected = PDF_EXPECTED_MEANS[col]
        status = "OK" if abs(actual - expected) <= 0.01 else "MISMATCH"
        print(f"  {col:16s}  actual={actual:6.2f}  expected={expected:6.2f}  [{status}]")

    bundle = train_and_save(Path(DEFAULT_DATA_PATH), Path(DEFAULT_ARTIFACT_PATH))
    print(f"\nSaved trained models to {DEFAULT_ARTIFACT_PATH}")
    print(f"Best model by LOO-CV RMSE: {bundle['best_model']}\n")
    print(bundle["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
