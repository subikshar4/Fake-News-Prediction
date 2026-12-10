"""Load trained artifacts and predict whether an article resembles each class."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.preprocessing import clean_text
from src.train_model import MODELS_DIR


def load_model_artifacts(model_dir: Path = MODELS_DIR) -> tuple[Any, Any]:
    model_dir = Path(model_dir)
    model_path = model_dir / "fake_news_model.pkl"
    vectorizer_path = model_dir / "tfidf_vectorizer.pkl"
    missing = [path.name for path in (model_path, vectorizer_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing trained artifact(s): {', '.join(missing)}. "
            "Place the dataset in dataset/ and run "
            "`python -m src.train_model` before making predictions."
        )
    return joblib.load(model_path), joblib.load(vectorizer_path)


def predict_news(text: str, model: Any, vectorizer: Any) -> str:
    """Return the predicted label; no probability-based confidence is implied."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a non-empty news article.")
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("The article contains no usable words after text cleaning.")
    prediction = model.predict(vectorizer.transform([cleaned]))[0]
    return str(prediction)
