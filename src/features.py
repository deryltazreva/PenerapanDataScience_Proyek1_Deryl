"""Shared feature engineering and preprocessing definitions for employee attrition."""

import pandas as pd

DROP_COLS = ["EmployeeId", "EmployeeCount", "Over18", "StandardHours"]
TARGET_COL = "Attrition"
DEFAULT_THRESHOLD = 0.27

EDUCATION_MAP = {
    1: "Below College",
    2: "College",
    3: "Bachelor",
    4: "Master",
    5: "Doctor",
}

SATISFACTION_MAP = {
    1: "Low",
    2: "Medium",
    3: "High",
    4: "Very High",
}

WORKLIFE_MAP = {
    1: "Low",
    2: "Good",
    3: "Excellent",
    4: "Outstanding",
}

PERFORMANCE_MAP = {
    1: "Low",
    2: "Good",
    3: "Excellent",
    4: "Outstanding",
}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-driven ratio and satisfaction summary features for modeling."""
    data = df.copy()
    data["MeanSatisfaction"] = (
        data["EnvironmentSatisfaction"]
        + data["JobSatisfaction"]
        + data["RelationshipSatisfaction"]
        + data["WorkLifeBalance"]
    ) / 4.0
    data["LowSatisfactionCount"] = (
        (data["EnvironmentSatisfaction"] == 1).astype(int)
        + (data["JobSatisfaction"] == 1).astype(int)
        + (data["RelationshipSatisfaction"] == 1).astype(int)
        + (data["WorkLifeBalance"] == 1).astype(int)
    )
    data["TenureRatio"] = data["YearsAtCompany"] / (data["TotalWorkingYears"] + 1)
    data["PromotionStagnation"] = data["YearsSinceLastPromotion"] / (
        data["YearsAtCompany"] + 1
    )
    data["IncomePerYear"] = data["MonthlyIncome"] / (data["TotalWorkingYears"] + 1)
    return data


def add_dashboard_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable categorical labels and brackets for BI dashboard analysis."""
    data = df.copy()
    if "Attrition" in data.columns and data["Attrition"].notna().all():
        data["AttritionStatus"] = data["Attrition"].astype(int).map({0: "Stayed", 1: "Left"})
    data["EducationLabel"] = data["Education"].map(EDUCATION_MAP)
    data["EnvironmentSatisfactionLabel"] = data["EnvironmentSatisfaction"].map(SATISFACTION_MAP)
    data["JobInvolvementLabel"] = data["JobInvolvement"].map(SATISFACTION_MAP)
    data["JobSatisfactionLabel"] = data["JobSatisfaction"].map(SATISFACTION_MAP)
    data["RelationshipSatisfactionLabel"] = data["RelationshipSatisfaction"].map(SATISFACTION_MAP)
    data["WorkLifeBalanceLabel"] = data["WorkLifeBalance"].map(WORKLIFE_MAP)
    data["PerformanceRatingLabel"] = data["PerformanceRating"].map(PERFORMANCE_MAP)
    data["AgeGroup"] = pd.cut(
        data["Age"],
        bins=[17, 25, 35, 45, 65],
        labels=["18-25", "26-35", "36-45", "46+"],
    ).astype(str)
    data["IncomeBracket"] = pd.cut(
        data["MonthlyIncome"],
        bins=[0, 3000, 6000, 10000, 25000],
        labels=["< $3,000", "$3,000 - $6,000", "$6,000 - $10,000", "> $10,000"],
    ).astype(str)
    data["TenureGroup"] = pd.cut(
        data["YearsAtCompany"],
        bins=[-1, 1, 3, 5, 10, 50],
        labels=["<= 1 yr", "2-3 yrs", "4-5 yrs", "6-10 yrs", "> 10 yrs"],
    ).astype(str)
    return data


def assign_risk_tier(prob: float, threshold: float = DEFAULT_THRESHOLD) -> str:
    """Categorize predicted attrition probability into HR action tiers."""
    if prob >= 0.50:
        return "High Risk"
    if prob >= threshold:
        return "Medium Risk"
    return "Low Risk"
