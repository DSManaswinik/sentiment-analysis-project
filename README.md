# Sentiment Analysis on IMDb Reviews

Classifies movie reviews as positive or negative, comparing three machine learning models with the rule-based VADER analyser.

## How it works

1. **Clean:** remove HTML, links, punctuation and stop words, then stem each word.
2. **Convert:** build TF-IDF features from single words and word pairs (up to 5,000).
3. **Train:** Naive Bayes, SVM and Random Forest, with 20% of the data held out for testing.
4. **Compare:** report accuracy, a confusion matrix and word clouds.

By default it uses a random sample of 5,000 reviews.

## How to run

```bash
git clone https://github.com/DSManaswinik/sentiment-analysis-project.git
cd sentiment-analysis-project
pip install pandas numpy scikit-learn nltk matplotlib seaborn plotly wordcloud joblib
```

Download the [IMDb dataset from Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews), save it as `data/IMDB Dataset.csv`, then run:

```bash
python main.py
```

When training finishes, you can type your own sentences. These are scored with VADER, not the trained models.

## Known issue

The reported VADER accuracy is too low. The code labels positive reviews as 2, while the dataset uses 1, so correct positive predictions are counted as wrong.

## Project structure

| Path | Purpose |
|---|---|
| `main.py` | Runs the full pipeline |
| `src/data_preprocessing.py` | Loads and cleans the reviews |
| `src/model_training.py` | Trains and evaluates the models |
| `src/visualization.py` | Creates the charts |
