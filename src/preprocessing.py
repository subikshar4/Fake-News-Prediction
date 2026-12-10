"""Dataset loading and deterministic text preprocessing."""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import nltk
import pandas as pd
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

LOGGER = logging.getLogger(__name__)
TOKENIZER = RegexpTokenizer(r"[a-z0-9]+")
NEGATIONS = {"no", "nor", "not", "never", "cannot", "without"}
_CONTRACTIONS = (
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"n't\b"), " not"),
)


def _english_stopwords() -> set[str]:
    """Use NLTK's English list when installed; fall back without a data download."""
    try:
        words = set(nltk.corpus.stopwords.words("english"))
    except LookupError:
        warnings.warn(
            "NLTK stopwords data is not installed; using scikit-learn's built-in "
            "English stopword list. Run `python -m nltk.downloader stopwords` "
            "to use NLTK's list.",
            RuntimeWarning,
            stacklevel=2,
        )
        words = set(ENGLISH_STOP_WORDS)
    return words - NEGATIONS


STOPWORDS = _english_stopwords()


def clean_text(text: object) -> str:
    """Lowercase, tokenize, and remove stopwords while retaining negations."""
    if not isinstance(text, str):
        return ""

    normalized = text.lower().replace("’", "'")
    for pattern, replacement in _CONTRACTIONS:
        normalized = pattern.sub(replacement, normalized)
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    tokens = TOKENIZER.tokenize(normalized)
    return " ".join(token for token in tokens if token not in STOPWORDS)


def normalize_label(value: object) -> str:
    """Map supported real/fake label spellings to the canonical labels."""
    label = str(value).strip().upper()
    if label in {"REAL", "TRUE"}:
        return "REAL"
    if label in {"FAKE", "FALSE"}:
        return "FAKE"
    raise ValueError(
        f"Unsupported label {value!r}. Labels must identify each row as REAL or FAKE."
    )


def _standardize_columns(
    frame: pd.DataFrame, source_label: str | None = None
) -> pd.DataFrame:
    columns = {str(column).strip().lower(): column for column in frame.columns}
    label_column = next(
        (columns[name] for name in ("label", "class", "category") if name in columns),
        None,
    )
    if label_column is None and source_label is None:
        raise ValueError(
            "The CSV needs a label column named 'label', 'class', or 'category'."
        )

    title_column = columns.get("title")
    text_column = columns.get("text") or columns.get("article")
    if title_column is None and text_column is None:
        raise ValueError("The CSV needs at least one 'title' or 'text' column.")

    standardized = pd.DataFrame(index=frame.index)
    standardized["title"] = frame[title_column] if title_column else None
    standardized["text"] = frame[text_column] if text_column else None
    standardized["label"] = (
        frame[label_column] if label_column is not None else source_label
    )
    return standardized


def _read_labeled_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    try:
        return _standardize_columns(pd.read_csv(path, low_memory=False))
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Dataset file is empty: {path}") from error


def load_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load a labeled news.csv or the common Fake.csv + True.csv pair."""
    dataset_dir = Path(dataset_dir)
    combined_path = dataset_dir / "news.csv"
    if combined_path.is_file():
        raw = _read_labeled_csv(combined_path)
        source = "news.csv"
    else:
        fake_path = dataset_dir / "Fake.csv"
        real_path = dataset_dir / "True.csv"
        if not fake_path.is_file() or not real_path.is_file():
            raise FileNotFoundError(
                "No training dataset was found. Put a labeled CSV at "
                f"{combined_path}, or provide both {fake_path} and {real_path}. "
                "See README.md for public dataset download and placement instructions."
            )
        fake = _standardize_columns(
            pd.read_csv(fake_path, low_memory=False), source_label="FAKE"
        )
        real = _standardize_columns(
            pd.read_csv(real_path, low_memory=False), source_label="REAL"
        )
        raw = pd.concat([fake, real], ignore_index=True)
        source = "Fake.csv + True.csv"

    missing_values = {
        column: int(raw[column].isna().sum()) for column in ("title", "text", "label")
    }
    original_rows = len(raw)
    raw = raw.dropna(subset=["label"]).copy()
    raw["label"] = raw["label"].map(normalize_label)
    raw["title"] = raw["title"].fillna("").astype(str)
    raw["text"] = raw["text"].fillna("").astype(str)
    raw["content"] = (raw["title"].str.strip() + " " + raw["text"].str.strip()).str.strip()
    raw = raw[raw["content"].ne("")].copy()

    duplicate_count = int(raw.duplicated(subset=["content", "label"]).sum())
    raw = raw.drop_duplicates(subset=["content", "label"]).reset_index(drop=True)
    raw["cleaned_text"] = raw["content"].map(clean_text)
    raw = raw[raw["cleaned_text"].ne("")].reset_index(drop=True)

    if raw.empty:
        raise ValueError("The dataset has no usable news text after cleaning.")
    if set(raw["label"].unique()) != {"FAKE", "REAL"}:
        raise ValueError(
            "The dataset must contain both FAKE and REAL examples after cleaning."
        )

    summary: dict[str, object] = {
        "source": source,
        "rows_before_cleaning": original_rows,
        "rows_after_cleaning": len(raw),
        "missing_values_before_cleaning": missing_values,
        "duplicate_rows_removed": duplicate_count,
        "class_distribution": {
            label: int(count) for label, count in raw["label"].value_counts().items()
        },
    }
    LOGGER.info(
        "Loaded %s rows from %s; removed %s duplicate rows.",
        len(raw),
        source,
        duplicate_count,
    )
    return raw, summary
