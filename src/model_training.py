from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import joblib
import numpy as np


class SentimentModelTrainer:
    def __init__(self):
        """Initialize models and vectorizer"""
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.models = {
            'naive_bayes': MultinomialNB(),
            'svm': SVC(kernel='rbf', probability=True),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
        }
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.best_model = None
        self.best_accuracy = 0

    def prepare_features(self, X_train, X_test):
        """Convert text to TF-IDF features"""
        print("🔄 Converting text to numerical features...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        return X_train_tfidf, X_test_tfidf

    def train_traditional_models(self, X_train, X_test, y_train, y_test):
        """Train and evaluate traditional ML models"""
        print("🤖 Training traditional ML models...")

        # Convert text to features
        X_train_tfidf, X_test_tfidf = self.prepare_features(X_train, X_test)

        results = {}

        for name, model in self.models.items():
            print(f"\n📊 Training {name.upper()}...")

            # Train model
            model.fit(X_train_tfidf, y_train)

            # Make predictions
            y_pred = model.predict(X_test_tfidf)

            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'predictions': y_pred,
                'classification_report': classification_report(y_test, y_pred)
            }

            print(f"✅ {name.upper()} Accuracy: {accuracy:.3f}")

            # Track best model
            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
                self.best_model = model

        return results

    def vader_sentiment_analysis(self, texts):
        """Use VADER for sentiment analysis"""
        print("🔮 Running VADER sentiment analysis...")

        predictions = []
        for text in texts:
            scores = self.vader_analyzer.polarity_scores(text)

            # Convert compound score to categorical prediction
            if scores['compound'] >= 0.05:
                predictions.append(2)  # Positive
            elif scores['compound'] <= -0.05:
                predictions.append(0)  # Negative
            else:
                predictions.append(1)  # Neutral

        return np.array(predictions)

    def save_best_model(self, filepath='models/best_sentiment_model.pkl'):
        """Save the best performing model"""
        if self.best_model is not None:
            joblib.dump({
                'model': self.best_model,
                'vectorizer': self.vectorizer
            }, filepath)
            print(f"💾 Best model saved to {filepath}")
