"""Unit tests for feature engineering, risk tiering, and project artifacts."""

from pathlib import Path
import pandas as pd

from src.features import (
    DEFAULT_THRESHOLD,
    DROP_COLS,
    TARGET_COL,
    add_dashboard_labels,
    add_engineered_features,
    assign_risk_tier,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "EmployeeId": 1,
                "Age": 28,
                "Attrition": 1.0,
                "BusinessTravel": "Travel_Frequently",
                "DailyRate": 500,
                "Department": "Sales",
                "DistanceFromHome": 10,
                "Education": 3,
                "EducationField": "Marketing",
                "EmployeeCount": 1,
                "EnvironmentSatisfaction": 1,
                "Gender": "Male",
                "HourlyRate": 50,
                "JobInvolvement": 2,
                "JobLevel": 1,
                "JobRole": "Sales Representative",
                "JobSatisfaction": 1,
                "MaritalStatus": "Single",
                "MonthlyIncome": 2400,
                "MonthlyRate": 10000,
                "NumCompaniesWorked": 2,
                "Over18": "Y",
                "OverTime": "Yes",
                "PercentSalaryHike": 12,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 2,
                "StandardHours": 80,
                "StockOptionLevel": 0,
                "TotalWorkingYears": 3,
                "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 1,
                "YearsAtCompany": 2,
                "YearsInCurrentRole": 1,
                "YearsSinceLastPromotion": 1,
                "YearsWithCurrManager": 1,
            }
        ]
    )


def test_add_engineered_features():
    df = _sample_df()
    out = add_engineered_features(df)
    assert out.loc[0, "MeanSatisfaction"] == (1 + 1 + 2 + 1) / 4.0
    assert out.loc[0, "LowSatisfactionCount"] == 3
    assert out.loc[0, "TenureRatio"] == 2 / (3 + 1)
    assert out.loc[0, "PromotionStagnation"] == 1 / (2 + 1)
    assert out.loc[0, "IncomePerYear"] == 2400 / (3 + 1)


def test_add_dashboard_labels():
    df = _sample_df()
    out = add_dashboard_labels(df)
    assert out.loc[0, "AttritionStatus"] == "Left"
    assert out.loc[0, "EducationLabel"] == "Bachelor"
    assert out.loc[0, "WorkLifeBalanceLabel"] == "Low"
    assert out.loc[0, "AgeGroup"] == "26-35"
    assert out.loc[0, "IncomeBracket"] == "< $3,000"
    assert out.loc[0, "TenureGroup"] == "2-3 yrs"


def test_assign_risk_tier():
    assert assign_risk_tier(0.10, DEFAULT_THRESHOLD) == "Low Risk"
    assert assign_risk_tier(0.27, DEFAULT_THRESHOLD) == "Medium Risk"
    assert assign_risk_tier(0.50, DEFAULT_THRESHOLD) == "High Risk"
    assert assign_risk_tier(0.85, DEFAULT_THRESHOLD) == "High Risk"


def test_required_project_artifacts_exist():
    assert Path("data/employee_data.csv").exists()
    assert Path("models/attrition_model.joblib").exists()
    assert Path("metabase.db.mv.db").exists()
    assert Path("deryltazreva-dashboard.png").exists()
    assert Path("predict.py").exists()
    assert "Attrition" == TARGET_COL
    assert "EmployeeId" in DROP_COLS
