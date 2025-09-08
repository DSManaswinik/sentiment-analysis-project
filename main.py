import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -------------------------------------------------------------------
# Fix imports by adding src to Python path
# -------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

try:
    from data_preprocessing import DataPreprocessor
    from model_training import SentimentModelTrainer
    from visualization import SentimentVisualizer
    print("✅ All modules imported successfully!")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("🔧 Please check that all files exist in src/ folder:")
    print("   - src/data_preprocessing.py")
    print("   - src/model_training.py")
    print("   - src/visualization.py")
    print("   - src/__init__.py (empty file)")
    sys.exit(1)


class SentimentAnalysisProject:
    def __init__(self):
        """Initialize the complete sentiment analysis pipeline"""
        print("🔧 Initializing project components...")

        self.df = None
        self.preprocessor = DataPreprocessor()
        print("✅ Data preprocessor loaded")

        self.trainer = SentimentModelTrainer()
        print("✅ Model trainer loaded")

        self.visualizer = SentimentVisualizer()
        print("✅ Visualizer loaded")

        print("✅ All components initialized successfully!")

    def run_complete_pipeline(self, use_sample_size=5000):
        """Execute the entire sentiment analysis pipeline"""
        print("\n🎯 SENTIMENT ANALYSIS PROJECT STARTING...")
        print("=" * 50)

        # Step 1: Load and preprocess data
        print("\n📁 STEP 1: Loading and preprocessing data")

        os.makedirs("data", exist_ok=True)
        os.makedirs("models", exist_ok=True)

        dataset_path = "data/IMDB Dataset.csv"
        if not os.path.exists(dataset_path):
            print(f"❌ Dataset not found at: {dataset_path}")
            print("📥 Please download the IMDb dataset from:")
            print("   https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
            return None

        self.df = self.preprocessor.load_data(file_path=dataset_path, use_sample_size=use_sample_size)
        if self.df is None:
            print("❌ Could not load dataset.")
            return None

        self.df = self.preprocessor.explore_data(self.df)
        self.df = self.preprocessor.preprocess_dataset(self.df)
        if self.df is None:
            print("❌ Preprocessing failed.")
            return None

        # Step 2: Visualization
        print("\n📊 STEP 2: Visualizing data distribution")
        try:
            self.visualizer.plot_sentiment_distribution(self.df)
            self.visualizer.create_wordcloud(self.df)
            print("✅ Visualizations created")
        except Exception as e:
            print(f"⚠️ Visualization skipped: {e}")

        # Step 3: Train/test split
        print("\n✂️ STEP 3: Splitting data for training")
        X = self.df["cleaned_text"]
        y = self.df["sentiment_encoded"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"📊 Training samples: {len(X_train)}")
        print(f"📊 Testing samples: {len(X_test)}")

        # Step 4: Train models
        print("\n🚀 STEP 4: Training ML models")
        results = self.trainer.train_traditional_models(X_train, X_test, y_train, y_test)

        # Step 5: VADER
        print("\n🔮 STEP 5: VADER sentiment analysis")
        try:
            X_test_original = self.df.loc[X_test.index, "review"]
            vader_predictions = self.trainer.vader_sentiment_analysis(X_test_original)
            vader_accuracy = accuracy_score(y_test, vader_predictions)
            print(f"✅ VADER Accuracy: {vader_accuracy:.3f}")
        except Exception as e:
            print(f"⚠️ VADER analysis failed: {e}")
            vader_accuracy = 0.0

        # Step 6: Visualization of results
        print("\n📈 STEP 6: Visualizing results")
        try:
            self.visualizer.plot_model_comparison(results)
            best_model_name = max(results.keys(), key=lambda k: results[k]["accuracy"])
            best_predictions = results[best_model_name]["predictions"]
            self.visualizer.plot_confusion_matrix(y_test, best_predictions, f"Best Model ({best_model_name})")
        except Exception as e:
            print(f"⚠️ Could not plot results: {e}")

        # Step 7: Save model
        print("\n💾 STEP 7: Saving best model")
        try:
            best_model_name = max(results.keys(), key=lambda k: results[k]["accuracy"])
            self.trainer.save_best_model(best_model_name)
        except Exception as e:
            print(f"⚠️ Could not save model: {e}")

        # Step 8: Summary
        print("\n📊 STEP 8: Results Summary")
        for model_name, result in results.items():
            print(f"  {model_name.upper():15}: {result['accuracy']:.3f}")
        print(f"  {'VADER':15}: {vader_accuracy:.3f}")
        print(f"\n🏆 Best Model: {best_model_name.upper()} ({results[best_model_name]['accuracy']:.3f})")

        # Step 9: Interactive prediction
        self.interactive_prediction()
        print("\n🎉 PROJECT COMPLETED SUCCESSFULLY!")
        return results

    def interactive_prediction(self):
        """Allow user to input custom text for sentiment prediction"""
        print("\n🎯 Try custom sentiment prediction! (type 'quit' to exit)")

        sample_texts = [
            "This movie is absolutely amazing! I loved every minute of it.",
            "Terrible film, waste of time and money. Completely disappointed.",
            "The movie was okay, nothing special but watchable.",
        ]
        for i, txt in enumerate(sample_texts, 1):
            print(f"   {i}. {txt}")

        while True:
            user_input = input("\n📝 Your text (or number 1-3): ").strip()
            if user_input.lower() in ["quit", "exit", ""]:
                break
            if user_input in ["1", "2", "3"]:
                user_input = sample_texts[int(user_input) - 1]
                print(f"Selected: {user_input}")

            # Clean text safely
            cleaned_text = self.preprocessor.clean_text(str(user_input))

            # VADER prediction
            vader_scores = self.trainer.vader_analyzer.polarity_scores(user_input)
            if vader_scores["compound"] >= 0.05:
                sentiment = "Positive 😊"
            elif vader_scores["compound"] <= -0.05:
                sentiment = "Negative 😞"
            else:
                sentiment = "Neutral 😐"

            print(f"🎯 Predicted sentiment: {sentiment}")
            print(f"📊 VADER scores: {vader_scores}")
            print(f"🔧 Cleaned text: '{cleaned_text[:100]}...' " if len(cleaned_text) > 100 else f"🔧 Cleaned text: '{cleaned_text}'")


def main():
    project = SentimentAnalysisProject()
    print("🔬 Running with sample data...")
    results = project.run_complete_pipeline(use_sample_size=5000)
    if not results:
        print("❌ Project failed. Check errors above.")


if __name__ == "__main__":
    main()
