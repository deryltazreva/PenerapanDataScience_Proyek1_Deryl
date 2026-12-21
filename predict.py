"""Simple Python prediction script for Jaya Jaya Maju employee attrition risk."""

import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.features import (
    DROP_COLS,
    TARGET_COL,
    add_engineered_features,
    assign_risk_tier,
)

MODEL_PATH = Path("models/attrition_model.joblib")


def load_artifact(model_path: Path = MODEL_PATH) -> dict:
    """Load the trained pipeline, threshold, and metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{model_path}'. "
            "Please execute notebook.ipynb first to train and export the model."
        )
    return joblib.load(model_path)


def prepare_features(df: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    """Drop non-feature columns and compute engineered features."""
    cols_to_drop = [c for c in DROP_COLS + [TARGET_COL] if c in df.columns]
    X = add_engineered_features(df.drop(columns=cols_to_drop))
    missing = [c for c in expected_columns if c not in X.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")
    return X[expected_columns]


def predict_dataframe(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Return a copy of df with attrition probability, prediction, and risk tier."""
    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]
    expected_columns = artifact["feature_columns"]

    X = prepare_features(df, expected_columns)
    probs = pipeline.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    result = df.copy()
    result["Attrition_Probability"] = probs.round(4)
    result["Predicted_Attrition"] = preds
    result["Predicted_Label"] = result["Predicted_Attrition"].map(
        {0: "Stay", 1: "Leave (Attrition Risk)"}
    )
    result["Risk_Tier"] = [assign_risk_tier(p, threshold) for p in probs]
    return result


def build_sample_profiles() -> pd.DataFrame:
    """Construct two realistic employee profiles (high-risk vs low-risk) for demo."""
    return pd.DataFrame([
        {
            "EmployeeId": 9001,
            "Age": 24,
            "BusinessTravel": "Travel_Frequently",
            "DailyRate": 450,
            "Department": "Sales",
            "DistanceFromHome": 22,
            "Education": 3,
            "EducationField": "Marketing",
            "EmployeeCount": 1,
            "EnvironmentSatisfaction": 1,
            "Gender": "Male",
            "HourlyRate": 45,
            "JobInvolvement": 1,
            "JobLevel": 1,
            "JobRole": "Sales Representative",
            "JobSatisfaction": 1,
            "MaritalStatus": "Single",
            "MonthlyIncome": 2300,
            "MonthlyRate": 12000,
            "NumCompaniesWorked": 3,
            "Over18": "Y",
            "OverTime": "Yes",
            "PercentSalaryHike": 11,
            "PerformanceRating": 3,
            "RelationshipSatisfaction": 2,
            "StandardHours": 80,
            "StockOptionLevel": 0,
            "TotalWorkingYears": 2,
            "TrainingTimesLastYear": 1,
            "WorkLifeBalance": 1,
            "YearsAtCompany": 1,
            "YearsInCurrentRole": 0,
            "YearsSinceLastPromotion": 1,
            "YearsWithCurrManager": 0,
        },
        {
            "EmployeeId": 9002,
            "Age": 41,
            "BusinessTravel": "Travel_Rarely",
            "DailyRate": 950,
            "Department": "Research & Development",
            "DistanceFromHome": 4,
            "Education": 4,
            "EducationField": "Life Sciences",
            "EmployeeCount": 1,
            "EnvironmentSatisfaction": 4,
            "Gender": "Female",
            "HourlyRate": 75,
            "JobInvolvement": 3,
            "JobLevel": 3,
            "JobRole": "Research Director",
            "JobSatisfaction": 4,
            "MaritalStatus": "Married",
            "MonthlyIncome": 12500,
            "MonthlyRate": 18000,
            "NumCompaniesWorked": 2,
            "Over18": "Y",
            "OverTime": "No",
            "PercentSalaryHike": 16,
            "PerformanceRating": 3,
            "RelationshipSatisfaction": 3,
            "StandardHours": 80,
            "StockOptionLevel": 2,
            "TotalWorkingYears": 16,
            "TrainingTimesLastYear": 3,
            "WorkLifeBalance": 3,
            "YearsAtCompany": 10,
            "YearsInCurrentRole": 6,
            "YearsSinceLastPromotion": 2,
            "YearsWithCurrManager": 7,
        },
    ])


def run_interactive(artifact: dict) -> None:
    """Prompt HR user for key employee attributes and predict attrition risk."""
    print("\n=== Prediksi Risiko Attrition Karyawan (Mode Interaktif) ===")
    sample = build_sample_profiles().iloc[1].to_dict()

    def ask(prompt_text: str, default, cast_fn):
        raw = input(f"{prompt_text} [{default}]: ").strip()
        return cast_fn(raw) if raw else default

    sample["Age"] = ask("Usia (Age)", 30, int)
    sample["Department"] = ask("Department (Sales / Research & Development / Human Resources)", "Sales", str)
    sample["JobRole"] = ask("JobRole (e.g. Sales Representative, Laboratory Technician, Research Scientist)", "Sales Representative", str)
    sample["JobLevel"] = ask("JobLevel (1-5)", 1, int)
    sample["MonthlyIncome"] = ask("MonthlyIncome ($)", 3200, int)
    sample["OverTime"] = ask("OverTime (Yes / No)", "Yes", str)
    sample["BusinessTravel"] = ask("BusinessTravel (Non-Travel / Travel_Rarely / Travel_Frequently)", "Travel_Frequently", str)
    sample["MaritalStatus"] = ask("MaritalStatus (Single / Married / Divorced)", "Single", str)
    sample["StockOptionLevel"] = ask("StockOptionLevel (0-3)", 0, int)
    sample["EnvironmentSatisfaction"] = ask("EnvironmentSatisfaction (1-4)", 2, int)
    sample["JobSatisfaction"] = ask("JobSatisfaction (1-4)", 2, int)
    sample["WorkLifeBalance"] = ask("WorkLifeBalance (1-4)", 2, int)
    sample["JobInvolvement"] = ask("JobInvolvement (1-4)", 2, int)
    sample["YearsAtCompany"] = ask("YearsAtCompany", 2, int)
    sample["TotalWorkingYears"] = ask("TotalWorkingYears", 4, int)

    df_single = pd.DataFrame([sample])
    res = predict_dataframe(df_single, artifact).iloc[0]
    print("\n--- Hasil Prediksi ---")
    print(f"Probabilitas Attrition : {res['Attrition_Probability']*100:.2f}%")
    print(f"Prediksi Status        : {res['Predicted_Label']}")
    print(f"Kategori Risiko        : {res['Risk_Tier']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict employee attrition risk for Jaya Jaya Maju."
    )
    parser.add_argument("--input", type=str, help="Path to input CSV file.")
    parser.add_argument("--output", type=str, help="Path to save predictions CSV.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive single-employee prediction.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(MODEL_PATH),
        help="Path to saved model artifact (.joblib).",
    )
    args = parser.parse_args()

    artifact = load_artifact(Path(args.model))
    print(f"Model loaded (Decision threshold = {artifact['threshold']:.2f})")

    if args.interactive:
        run_interactive(artifact)
        return

    if args.input:
        df_in = pd.read_csv(args.input)
        preds = predict_dataframe(df_in, artifact)
        if args.output:
            preds.to_csv(args.output, index=False)
            print(f"Saved {len(preds)} predictions to '{args.output}'.")
        else:
            cols = ["EmployeeId", "Department", "JobRole", "OverTime", "MonthlyIncome", "Attrition_Probability", "Predicted_Label", "Risk_Tier"]
            cols = [c for c in cols if c in preds.columns]
            print(preds[cols].sort_values("Attrition_Probability", ascending=False).head(15).to_string(index=False))
        return

    # Default demo: sample profiles + top high-risk unlabeled employees
    print("\n=== 1. Demo Prediksi Profil Karyawan Baru ===")
    demo_df = build_sample_profiles()
    demo_preds = predict_dataframe(demo_df, artifact)
    print(
        demo_preds[
            ["EmployeeId", "JobRole", "OverTime", "MonthlyIncome", "Attrition_Probability", "Predicted_Label", "Risk_Tier"]
        ].to_string(index=False)
    )

    raw_path = Path("data/employee_data.csv")
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path)
        df_unlabeled = df_raw[df_raw["Attrition"].isna()].copy()
        if not df_unlabeled.empty:
            unlabeled_preds = predict_dataframe(df_unlabeled, artifact)
            print(f"\n=== 2. Top 10 Karyawan Berisiko Tertinggi (dari {len(unlabeled_preds)} Data Belum Berlabel) ===")
            print(
                unlabeled_preds[
                    ["EmployeeId", "Department", "JobRole", "OverTime", "MonthlyIncome", "Attrition_Probability", "Risk_Tier"]
                ]
                .sort_values("Attrition_Probability", ascending=False)
                .head(10)
                .to_string(index=False)
            )


if __name__ == "__main__":
    main()
