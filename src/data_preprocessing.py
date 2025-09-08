import pandas as pd
import numpy as np
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import matplotlib.pyplot as plt
import seaborn as sns
import os
import nltk

# Ensure all required NLTK data is available
for pkg in ["stopwords", "punkt", "punkt_tab", "vader_lexicon"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}") if "punkt" in pkg else nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg)

# Download required NLTK data
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('vader_lexicon')


class DataPreprocessor:
    def __init__(self):
        """Initialize the preprocessor with required NLTK components"""
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    def load_data(self, file_path='data/IMDB Dataset.csv', use_sample_size=None):
        """Load IMDb dataset from CSV file"""

        # Check if file exists
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            print("Please ensure you've downloaded the IMDb dataset and placed it in the data/ folder")
            print("Download from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
            return None

        try:
            print(f"📁 Loading dataset from: {file_path}")
            df = pd.read_csv(file_path)

            # Check if columns exist
            if 'review' not in df.columns or 'sentiment' not in df.columns:
                print("❌ Expected columns 'review' and 'sentiment' not found in dataset")
                print("Available columns:", df.columns.tolist())
                return None

            print(f"✅ Dataset loaded successfully!")
            print(f"📊 Total samples: {len(df)}")
            print(f"📊 Columns: {list(df.columns)}")

            # Show sentiment distribution
            sentiment_counts = df['sentiment'].value_counts()
            print(f"📊 Sentiment distribution:")
            for sentiment, count in sentiment_counts.items():
                print(f"   {sentiment}: {count} samples")

            # Use sample if specified (helpful for testing)
            if use_sample_size and use_sample_size < len(df):
                print(f"🔬 Using sample of {use_sample_size} rows for testing")
                df = df.sample(n=use_sample_size, random_state=42).reset_index(drop=True)

            return df

        except Exception as e:
            print(f"❌ Error loading dataset: {str(e)}")
            return None

    def explore_data(self, df):
        """Explore the dataset structure and content"""
        if df is None:
            return

        print("\n🔍 DATASET EXPLORATION:")
        print("=" * 40)

        # Basic info
        print(f"Shape: {df.shape}")
        print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")

        # Check for missing values
        print(f"\nMissing values:")
        print(df.isnull().sum())

        # Sample reviews
        print(f"\n📝 Sample reviews:")
        for i in range(min(3, len(df))):
            print(f"\nReview {i + 1} ({df.iloc[i]['sentiment']}):")
            print(f"'{df.iloc[i]['review'][:200]}...'" if len(df.iloc[i]['review']) > 200
                  else f"'{df.iloc[i]['review']}'")

        # Review length statistics
        df['review_length'] = df['review'].str.len()
        print(f"\n📏 Review length statistics:")
        print(df['review_length'].describe())

        return df

    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""

        # Convert to string and lowercase
        text = str(text).lower()

        # Remove HTML tags (IMDb reviews might have some)
        text = re.sub(r'<.*?>', '', text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)

        # Remove special characters and digits but keep spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Tokenize
        words = word_tokenize(text)

        # Remove stopwords and stem (keep words longer than 2 characters)
        processed_words = [
            self.stemmer.stem(word) for word in words
            if word not in self.stop_words and len(word) > 2
        ]

        return ' '.join(processed_words)

    def preprocess_dataset(self, df):
        """Apply preprocessing to the entire dataset"""
        if df is None:
            print("❌ No dataset to preprocess")
            return None

        print("\n🔄 Preprocessing text data...")

        # Remove any rows with missing reviews
        initial_count = len(df)
        df = df.dropna(subset=['review', 'sentiment']).reset_index(drop=True)
        final_count = len(df)

        if initial_count != final_count:
            print(f"📊 Removed {initial_count - final_count} rows with missing data")

        # Clean the text data
        print("🧹 Cleaning text data...")
        df['cleaned_text'] = df['review'].apply(self.clean_text)

        # Remove empty cleaned texts
        df = df[df['cleaned_text'].str.len() > 0].reset_index(drop=True)

        # Convert sentiment labels to numeric (IMDb has 'positive'/'negative')
        print("🔢 Encoding sentiment labels...")
        sentiment_mapping = {'negative': 0, 'positive': 1}
        df['sentiment_encoded'] = df['sentiment'].map(sentiment_mapping)

        # Check if mapping worked
        if df['sentiment_encoded'].isnull().any():
            print("⚠️ Warning: Some sentiment labels couldn't be mapped")
            unique_sentiments = df['sentiment'].unique()
            print(f"Unique sentiments found: {unique_sentiments}")

        # Add some useful features
        df['original_length'] = df['review'].str.len()
        df['cleaned_length'] = df['cleaned_text'].str.len()
        df['word_count'] = df['cleaned_text'].str.split().str.len()

        print(f"✅ Preprocessing complete!")
        print(f"📊 Final dataset shape: {df.shape}")
        print(f"📊 Average review length: {df['original_length'].mean():.0f} characters")
        print(f"📊 Average word count: {df['word_count'].mean():.0f} words")

        return df

    def save_processed_data(self, df, filepath='data/processed_imdb_data.csv'):
        """Save processed data for future use"""
        if df is not None:
            df.to_csv(filepath, index=False)
            print(f"💾 Processed data saved to: {filepath}")


# Test the preprocessing with sample
if __name__ == "__main__":
    preprocessor = DataPreprocessor()

    # Load data (use small sample first to test)
    df = preprocessor.load_data(use_sample_size=1000)  # Start with 1000 samples

    if df is not None:
        # Explore the data
        df = preprocessor.explore_data(df)

        # Preprocess the data
        df = preprocessor.preprocess_dataset(df)

        # Save processed data
        preprocessor.save_processed_data(df)

        print("\n🎉 Preprocessing test completed successfully!")
