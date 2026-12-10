# Fake News Detection Using NLP and Machine Learning

An academic, modular Python application that compares text-classification models
and predicts whether a supplied article resembles labeled REAL or FAKE examples.
It is a machine-learning experiment, not an independent fact-checker.

## Problem statement and objectives

Misleading and factual articles can share vocabulary and writing styles. This
project uses natural-language processing and supervised classification to learn
patterns from a labeled news dataset. It demonstrates data validation, text
preprocessing, TF-IDF feature extraction, train/test evaluation, model comparison,
and prediction through Streamlit.

## Technologies

Python, Pandas, NumPy, NLTK, scikit-learn, TF-IDF, Logistic Regression, Passive
Aggressive Classifier, Multinomial Naive Bayes, Matplotlib, Seaborn, optional
WordCloud, Streamlit, and Joblib.

## Dataset

No dataset or model is bundled. Obtain a public dataset such as the Kaggle
[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
and follow its license and usage terms. Kaggle may require an account to download.

Two layouts are supported:

1. A single `dataset/news.csv` with a `label` (or `class` / `category`) column,
   plus `title`, `text`, or both. Labels must identify examples as `REAL`/`TRUE`
   or `FAKE`/`FALSE`.
2. The common Kaggle pair, `dataset/Fake.csv` and `dataset/True.csv`. Their
   respective source files provide the FAKE and REAL labels.

Copy the CSV file(s) into the project's `dataset` folder. Missing title/text
values are treated as empty, rows without a label or usable text are removed,
and duplicate article/label pairs are removed. The training report records the
missing-value counts, duplicate count, and class distribution. Numeric or other
ambiguous label encodings are rejected rather than guessed.

## Project architecture

```text
Fake_News_Detection/
├── dataset/                 # Add the public CSV file(s) here
├── models/                  # Trained Joblib model and TF-IDF vectorizer
├── outputs/                 # Metrics, dataset summary, and plots
├── src/
│   ├── preprocessing.py     # CSV validation, labels, and text cleaning
│   ├── train_model.py       # EDA, split, training, selection, and persistence
│   ├── prediction.py        # Artifact loading and single-article prediction
│   └── evaluation.py        # Metrics and evaluation visualizations
├── tests/
│   └── test_pipeline.py     # Focused automated tests
├── app.py                   # Streamlit application
├── requirements.txt
└── README.md
```

Text is lowercased, tokenized with NLTK, cleaned of punctuation, and stripped of
English stopwords while retaining negations such as "not" and "never". NLTK's
stopword corpus is used when available; otherwise the installed scikit-learn
English stopword list is used with a warning. The NLTK tokenizer itself does not
need a separately downloaded tokenizer model.

The dataset is split with stratification and a fixed random state. Each model
gets its own TF-IDF vectorizer, fitted on training text only, so test text does
not leak into feature selection. The best model is selected by FAKE-class
F1-score, with accuracy as the tie-breaker. The reported accuracy, precision,
recall, and F1-score are calculated on the held-out test set; precision, recall,
and F1 treat FAKE as the positive class.

## Install and run in VS Code (Windows PowerShell)

Open this project folder in VS Code and run these commands in the integrated
terminal:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow scripts for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Then download the dataset manually as described above and copy it to `dataset\`.
Train and generate reports:

```powershell
python -m src.train_model
```

Launch the application:

```powershell
streamlit run app.py
```

The project Streamlit configuration sets the default port to `8502`, so open
`http://localhost:8502` after launch. If that port is already in use, stop the
other process using it or choose another port with
`streamlit run app.py --server.port 8503`.

To run the automated checks (they use small test-only fixtures, not a training
dataset or reported project results):

```powershell
python -m unittest discover -s tests -v
```

If NLTK's stopword corpus is not already available, the project uses its
documented scikit-learn fallback. To explicitly install that NLTK corpus:

```powershell
python -m nltk.downloader stopwords
```

The project expects you to provide the dataset before training. Without it,
training stops and prints the expected file paths and points to this README.
The app can still start before training and explains why predictions are
unavailable.

## Training outputs and results

Training creates:

- `models/fake_news_model.pkl` and `models/tfidf_vectorizer.pkl`
- `outputs/evaluation_results.json` with model metrics and the best model's
  classification report
- `outputs/confusion_matrix.png` and `outputs/model_comparison.png`
- `outputs/news_distribution.png`, `outputs/dataset_summary.json`, and
  `outputs/word_frequencies.csv`
- `outputs/wordcloud_fake.png` and `outputs/wordcloud_real.png` when the optional
  WordCloud package is installed and class text is available

No model scores are stated here because the dataset has not been supplied and
the models have not been evaluated on it. Read the generated JSON and charts
after training to see measured results for your dataset and fixed held-out split.

## Application screenshots

Add your own screenshots here after running the trained application. None are
included because no real dataset or trained run has been provided.

## Limitations

- Predictions reflect patterns in the supplied dataset and may reproduce its
  label noise, source bias, topic distribution, and time period.
- A text classifier cannot independently establish whether a claim is true.
- Writing style and vocabulary alone are weak substitutes for source checking.
- Test metrics describe one held-out split and are not a guarantee of
  performance on new sources or future articles.
- Numeric labels are intentionally not inferred because their meaning varies
  by dataset.

## Future enhancements

- Add source-aware and time-based evaluation, cross-validation, and tuning.
- Compare additional models and calibrated probabilities with suitable
  validation.
- Add multilingual preprocessing and model monitoring for data drift.
- Add source citations and human review workflows without presenting the
  classifier as a fact-checking authority.
