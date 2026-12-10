"""Train and compare fake-news classifiers without vectorization leakage."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier

from src.evaluation import (
    evaluate_predictions,
    save_confusion_matrix,
    save_json,
    save_model_comparison,
)
from src.preprocessing import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RANDOM_STATE = 42
LOGGER = logging.getLogger(__name__)


def generate_eda(
    frame: pd.DataFrame, summary: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    """Save dataset overview, class counts, word frequencies, and optional clouds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = frame["label"].value_counts().reindex(["REAL", "FAKE"], fill_value=0)
    figure, axis = plt.subplots(figsize=(7, 5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, ax=axis)
    axis.set(title="News Class Distribution", xlabel="Class", ylabel="Article count")
    figure.tight_layout()
    figure.savefig(output_dir / "news_distribution.png", dpi=150)
    plt.close(figure)

    word_counts: dict[str, dict[str, int]] = {}
    for label in ("FAKE", "REAL"):
        counts_for_label = (
            pd.Series(" ".join(frame.loc[frame["label"] == label, "cleaned_text"]).split())
            .value_counts()
            .head(30)
        )
        word_counts[label] = {str(word): int(count) for word, count in counts_for_label.items()}
    pd.DataFrame(
        [
            {"label": label, "word": word, "frequency": frequency}
            for label, frequencies in word_counts.items()
            for word, frequency in frequencies.items()
        ]
    ).to_csv(output_dir / "word_frequencies.csv", index=False)

    try:
        from wordcloud import WordCloud
    except ImportError:
        LOGGER.info("wordcloud is not installed; skipping optional word-cloud images.")
    else:
        for label in ("FAKE", "REAL"):
            text = " ".join(frame.loc[frame["label"] == label, "cleaned_text"])
            if text.strip():
                cloud = WordCloud(
                    width=1000, height=500, background_color="white", collocations=False
                ).generate(text)
                figure, axis = plt.subplots(figsize=(10, 5))
                axis.imshow(cloud, interpolation="bilinear")
                axis.axis("off")
                axis.set_title(f"Most Frequent Words - {label}")
                figure.tight_layout()
                figure.savefig(output_dir / f"wordcloud_{label.lower()}.png", dpi=150)
                plt.close(figure)

    summary = {
        **summary,
        "class_distribution": {
            label: int(count) for label, count in counts.items()
        },
        "dataset_information": {
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "missing_values_after_cleaning": {
                column: int(count)
                for column, count in frame[["title", "text", "label"]].isna().sum().items()
            },
        },
        "top_word_frequencies": word_counts,
    }
    save_json(summary, output_dir / "dataset_summary.json")
    return summary


def _build_models() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Passive Aggressive Classifier": PassiveAggressiveClassifier(
            max_iter=1000, random_state=RANDOM_STATE, tol=1e-3
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    }


def train_model(
    dataset_dir: Path = DATASET_DIR,
    model_dir: Path = MODELS_DIR,
    output_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Train each classifier and persist the best model with its vectorizer."""
    dataset_dir, model_dir, output_dir = map(Path, (dataset_dir, model_dir, output_dir))
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, summary = load_dataset(dataset_dir)
    summary = generate_eda(frame, summary, output_dir)

    class_counts = frame["label"].value_counts()
    if int(class_counts.min()) < 2:
        raise ValueError("At least two cleaned examples per class are needed for a split.")
    test_size = max(0.2, 2 / len(frame))
    if test_size >= 1:
        raise ValueError("Not enough rows to create both training and test sets.")

    x_train, x_test, y_train, y_test = train_test_split(
        frame["cleaned_text"],
        frame["label"],
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=frame["label"],
    )
    results: dict[str, dict[str, Any]] = {}
    fitted_artifacts: dict[str, tuple[Any, TfidfVectorizer]] = {}

    for name, classifier in _build_models().items():
        vectorizer = TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        x_train_features = vectorizer.fit_transform(x_train)
        x_test_features = vectorizer.transform(x_test)
        classifier.fit(x_train_features, y_train)
        predictions = classifier.predict(x_test_features)
        results[name] = evaluate_predictions(y_test, predictions)
        fitted_artifacts[name] = (classifier, vectorizer)

    # F1 for the FAKE class is the primary ranking metric; ties use accuracy.
    best_name = max(
        results,
        key=lambda name: (results[name]["f1_score"], results[name]["accuracy"]),
    )
    best_model, best_vectorizer = fitted_artifacts[best_name]
    best_predictions = best_model.predict(best_vectorizer.transform(x_test))

    joblib.dump(best_model, model_dir / "fake_news_model.pkl")
    joblib.dump(best_vectorizer, model_dir / "tfidf_vectorizer.pkl")
    save_confusion_matrix(
        y_test,
        best_predictions,
        output_dir / "confusion_matrix.png",
        best_name,
    )
    save_model_comparison(results, output_dir / "model_comparison.png")

    evaluation = {
        "best_model": best_name,
        "selection_metric": "FAKE-class F1-score, with accuracy as a tie-breaker",
        "random_state": RANDOM_STATE,
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "results": results,
        "best_classification_report": results[best_name]["classification_report"],
        "dataset": summary,
    }
    save_json(evaluation, output_dir / "evaluation_results.json")
    LOGGER.info(
        "Best model: %s (accuracy %.3f, FAKE F1 %.3f)",
        best_name,
        results[best_name]["accuracy"],
        results[best_name]["f1_score"],
    )
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        evaluation = train_model(args.dataset_dir, args.model_dir, args.output_dir)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))
    print(f"Training completed. Best model: {evaluation['best_model']}")
    print(f"Evaluation details: {args.output_dir / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()
