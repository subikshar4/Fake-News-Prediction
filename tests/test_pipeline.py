"""Focused tests for preprocessing, CSV handling, training, and prediction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.prediction import load_model_artifacts, predict_news
from src.preprocessing import clean_text, load_dataset
from src.train_model import train_model


class PreprocessingTests(unittest.TestCase):
    def test_clean_text_preserves_negations_and_removes_punctuation(self) -> None:
        cleaned = clean_text("This isn't verified, and it is NOT true!")
        self.assertIn("not", cleaned.split())
        self.assertNotIn(",", cleaned)
        self.assertNotIn("!", cleaned)

    def test_dataset_loader_removes_duplicates_and_handles_missing_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            pd.DataFrame(
                [
                    {"title": "Verified report", "text": "official confirmed facts", "label": "REAL"},
                    {"title": "Verified report", "text": "official confirmed facts", "label": "REAL"},
                    {"title": "Wild rumor", "text": None, "label": "FAKE"},
                    {"title": "False claim", "text": "fabricated story", "label": "FAKE"},
                ]
            ).to_csv(dataset_dir / "news.csv", index=False)

            frame, summary = load_dataset(dataset_dir)

            self.assertEqual(len(frame), 3)
            self.assertEqual(summary["duplicate_rows_removed"], 1)
            self.assertEqual(summary["missing_values_before_cleaning"]["text"], 1)

    def test_dataset_loader_supports_separate_unlabeled_source_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory)
            pd.DataFrame(
                [{"title": "Rumor", "text": "fabricated story"}]
            ).to_csv(dataset_dir / "Fake.csv", index=False)
            pd.DataFrame(
                [{"title": "Report", "text": "verified account"}]
            ).to_csv(dataset_dir / "True.csv", index=False)

            frame, summary = load_dataset(dataset_dir)

            self.assertEqual(set(frame["label"]), {"FAKE", "REAL"})
            self.assertEqual(summary["source"], "Fake.csv + True.csv")


class TrainingPipelineTests(unittest.TestCase):
    def test_training_saves_comparable_artifacts_and_predicts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_dir = root / "dataset"
            model_dir = root / "models"
            output_dir = root / "outputs"
            dataset_dir.mkdir()
            rows = []
            for index in range(20):
                rows.append(
                    {
                        "title": f"Official report {index}",
                        "text": f"verified government records confirm event number {index}",
                        "label": "REAL",
                    }
                )
                rows.append(
                    {
                        "title": f"Secret rumor {index}",
                        "text": f"fabricated shocking conspiracy claim number {index}",
                        "label": "FAKE",
                    }
                )
            pd.DataFrame(rows).to_csv(dataset_dir / "news.csv", index=False)

            evaluation = train_model(dataset_dir, model_dir, output_dir)
            model, vectorizer = load_model_artifacts(model_dir)

            self.assertEqual(
                set(evaluation["results"]),
                {
                    "Logistic Regression",
                    "Passive Aggressive Classifier",
                    "Multinomial Naive Bayes",
                },
            )
            self.assertEqual(
                predict_news("fabricated shocking conspiracy rumor", model, vectorizer),
                "FAKE",
            )
            self.assertTrue((output_dir / "confusion_matrix.png").is_file())
            self.assertTrue((output_dir / "model_comparison.png").is_file())

    def test_prediction_rejects_empty_and_unusable_text(self) -> None:
        with self.assertRaises(ValueError):
            predict_news("   ", object(), object())
        with self.assertRaises(ValueError):
            predict_news("!!!", object(), object())


if __name__ == "__main__":
    unittest.main()
