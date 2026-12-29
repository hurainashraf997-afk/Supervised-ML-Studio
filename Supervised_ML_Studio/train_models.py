from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
RANDOM_STATE = 42


def create_datasets():
    rng = np.random.default_rng(RANDOM_STATE)

    n = 600
    area = rng.integers(550, 4200, n)
    bedrooms = rng.integers(1, 7, n)
    bathrooms = rng.integers(1, 5, n)
    age = rng.integers(0, 45, n)
    location = rng.choice(["Central", "Suburban", "Outskirts"], n, p=[0.35, 0.4, 0.25])
    parking = rng.choice(["Yes", "No"], n, p=[0.72, 0.28])
    location_bonus = pd.Series(location).map({"Central": 1800000, "Suburban": 850000, "Outskirts": 250000}).to_numpy()
    parking_bonus = np.where(parking == "Yes", 450000, 0)
    noise = rng.normal(0, 450000, n)
    price = (
        area * 5200 + bedrooms * 650000 + bathrooms * 420000
        - age * 38000 + location_bonus + parking_bonus + noise
    )
    house = pd.DataFrame({
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age,
        "location": location,
        "parking": parking,
        "price": np.maximum(price, 1200000).round(0).astype(int)
    })
    house.to_csv(DATA / "house_prices.csv", index=False)

    n = 900
    income = rng.integers(18000, 250000, n)
    loan = rng.integers(100000, 5000000, n)
    credit = rng.integers(450, 851, n)
    term = rng.choice([120, 180, 240, 300, 360], n)
    employment = rng.choice(["Salaried", "Self-Employed", "Unemployed"], n, p=[0.58, 0.32, 0.10])
    education = rng.choice(["Graduate", "Not Graduate"], n, p=[0.62, 0.38])
    area_type = rng.choice(["Urban", "Semiurban", "Rural"], n)
    score = (
        (income / 1000) * 0.65
        + credit * 0.12
        - (loan / 100000) * 0.9
        - (term / 12) * 0.18
        + np.where(employment == "Salaried", 13, np.where(employment == "Self-Employed", 5, -18))
        + np.where(education == "Graduate", 5, 0)
        + np.where(area_type == "Urban", 2, 0)
        + rng.normal(0, 12, n)
    )
    eligible = np.where(score > 48, "Eligible", "Not Eligible")
    loan_df = pd.DataFrame({
        "applicant_income": income,
        "loan_amount": loan,
        "credit_score": credit,
        "loan_term_months": term,
        "employment_status": employment,
        "education": education,
        "property_area": area_type,
        "eligibility": eligible
    })
    loan_df.to_csv(DATA / "loan_eligibility.csv", index=False)


def make_preprocessor(numeric, categorical):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])


def train_regression():
    df = pd.read_csv(DATA / "house_prices.csv")
    X = df.drop(columns="price")
    y = df["price"]
    numeric = ["area_sqft", "bedrooms", "bathrooms", "age_years"]
    categorical = ["location", "parking"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    algorithms = {
        "Linear Regression": LinearRegression(),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=7),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=180, max_depth=12, random_state=RANDOM_STATE)
    }
    results = []
    for name, estimator in algorithms.items():
        pipe = Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        key = name.lower().replace(" ", "_")
        joblib.dump(pipe, MODELS / f"house_{key}.joblib")
        results.append({
            "model": name,
            "r2": float(r2_score(y_test, pred)),
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred)))
        })
    return results


def train_classification():
    df = pd.read_csv(DATA / "loan_eligibility.csv")
    X = df.drop(columns="eligibility")
    y = df["eligibility"]
    numeric = ["applicant_income", "loan_amount", "credit_score", "loan_term_months"]
    categorical = ["employment_status", "education", "property_area"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    algorithms = {
        "Logistic Regression": LogisticRegression(max_iter=1500),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=9),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=12, random_state=RANDOM_STATE)
    }
    results = []
    for name, estimator in algorithms.items():
        pipe = Pipeline([("prep", make_preprocessor(numeric, categorical)), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        key = name.lower().replace(" ", "_")
        joblib.dump(pipe, MODELS / f"loan_{key}.joblib")
        results.append({
            "model": name,
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, pos_label="Eligible", zero_division=0)),
            "recall": float(recall_score(y_test, pred, pos_label="Eligible", zero_division=0)),
            "f1": float(f1_score(y_test, pred, pos_label="Eligible", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=["Not Eligible", "Eligible"]).tolist()
        })
    return results


if __name__ == "__main__":
    print("Preparing educational datasets...")
    create_datasets()
    print("Training regression and classification models...")
    results = {
        "regression": train_regression(),
        "classification": train_classification()
    }
    with open(MODELS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nTraining completed successfully.")
    print(f"Datasets saved in: {DATA}")
    print(f"Trained models and metrics saved in: {MODELS}")
