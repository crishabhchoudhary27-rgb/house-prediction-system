import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "house_data.csv"
MODEL_PATH = BASE_DIR / "model" / "house_price_model.joblib"


def generate_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 320

    data = pd.DataFrame(
        {
            "area": rng.integers(700, 4500, size=n),
            "bedrooms": rng.integers(1, 6, size=n),
            "bathrooms": rng.integers(1, 4, size=n),
            "stories": rng.integers(1, 4, size=n),
            "parking": rng.integers(0, 3, size=n),
            "age": rng.integers(0, 40, size=n),
        }
    )

    locations = ["Downtown", "Suburb", "City Center", "Rural"]
    data["location"] = rng.choice(locations, size=n, p=[0.35, 0.30, 0.20, 0.15])

    location_boost = {
        "Downtown": 90000,
        "Suburb": 42000,
        "City Center": 65000,
        "Rural": 18000,
    }
    data["price"] = (
        1800 * data["area"]
        + 65000 * data["bedrooms"]
        + 40000 * data["bathrooms"]
        + 24000 * data["stories"]
        + 15000 * data["parking"]
        - 1400 * data["age"]
        + data["location"].map(location_boost)
        + rng.normal(0, 25000, size=n)
    )
    data["price"] = data["price"].round(2)
    data["price"] = data["price"].clip(lower=100000)
    return data


def train_model() -> None:
    data = generate_data()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA_PATH, index=False)

    feature_columns = [
        "area",
        "bedrooms",
        "bathrooms",
        "stories",
        "parking",
        "age",
        "location",
    ]
    X = data[feature_columns]
    y = data["price"]

    numeric_features = ["area", "bedrooms", "bathrooms", "stories", "parking", "age"]
    categorical_features = ["location"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "regressor",
                RandomForestRegressor(n_estimators=220, random_state=42, max_depth=12),
            ),
        ]
    )

    model.fit(X, y)

    MODEl_PATH = MODEL_PATH
    MODEl_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEl_PATH)

    predictions = model.predict(X)
    mae = mean_absolute_error(y, predictions)
    r2 = r2_score(y, predictions)

    print(f"Training complete. MAE: {mae:,.2f}")
    print(f"R2 score: {r2:.3f}")
    print(f"Model saved to {MODEl_PATH}")


if __name__ == "__main__":
    train_model()
