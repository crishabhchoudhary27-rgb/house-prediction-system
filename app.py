from pathlib import Path
import subprocess
import sys
import sqlite3
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "house_price_model.joblib"
DB_PATH = BASE_DIR / "predictions.db"

app = Flask(__name__)


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            area REAL NOT NULL,
            bedrooms INTEGER NOT NULL,
            bathrooms INTEGER NOT NULL,
            stories INTEGER NOT NULL,
            parking INTEGER NOT NULL,
            age INTEGER NOT NULL,
            location TEXT NOT NULL,
            predicted_price REAL NOT NULL
        )
        """)
    conn.commit()
    conn.close()


def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    subprocess.run(
        [sys.executable, str(BASE_DIR / "train_model.py")],
        cwd=str(BASE_DIR),
        check=True,
    )
    return joblib.load(MODEL_PATH)


init_db()
MODEL = load_model()


def get_recent_predictions(limit: int = 10) -> list[dict[str, Any]]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def predict_price(features: dict[str, Any]) -> float:
    frame = pd.DataFrame([features])
    prediction = MODEL.predict(frame)[0]
    return round(float(prediction), 2)


@app.route("/", methods=["GET", "POST"])
def index():
    history = get_recent_predictions()
    if request.method == "POST":
        try:
            features = {
                "area": float(request.form["area"]),
                "bedrooms": int(request.form["bedrooms"]),
                "bathrooms": int(request.form["bathrooms"]),
                "stories": int(request.form["stories"]),
                "parking": int(request.form["parking"]),
                "age": int(request.form["age"]),
                "location": request.form["location"],
            }
            prediction = predict_price(features)

            conn = sqlite3.connect(DB_PATH)
            conn.execute(
                """
                INSERT INTO predictions (created_at, area, bedrooms, bathrooms, stories, parking, age, location, predicted_price)
                VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    features["area"],
                    features["bedrooms"],
                    features["bathrooms"],
                    features["stories"],
                    features["parking"],
                    features["age"],
                    features["location"],
                    prediction,
                ),
            )
            conn.commit()
            conn.close()

            return render_template(
                "index.html",
                prediction=prediction,
                history=get_recent_predictions(),
                form=features,
            )
        except Exception as exc:
            return render_template(
                "index.html",
                prediction=None,
                history=history,
                error=str(exc),
                form=request.form,
            )

    return render_template(
        "index.html", prediction=None, history=history, form=None, error=None
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        features = {
            "area": float(payload["area"]),
            "bedrooms": int(payload["bedrooms"]),
            "bathrooms": int(payload["bathrooms"]),
            "stories": int(payload["stories"]),
            "parking": int(payload["parking"]),
            "age": int(payload["age"]),
            "location": payload["location"],
        }
        prediction = predict_price(features)
        return jsonify({"predicted_price": prediction, "status": "success"})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
