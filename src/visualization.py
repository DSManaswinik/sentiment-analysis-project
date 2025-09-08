import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix


class SentimentVisualizer:
    def __init__(self):
        """Initialize visualization settings"""
        # Fix for matplotlib seaborn style issue
        try:
            plt.style.use('seaborn-v0_8')  # New seaborn style name
        except:
            try:
                plt.style.use('seaborn')  # Fallback to old name
            except:
                plt.style.use('default')  # Use default if seaborn not available
                print("ℹ️ Using default matplotlib style")

        # Set seaborn color palette
        sns.set_palette("husl")

        # Set figure parameters for better display
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['font.size'] = 11

    def plot_sentiment_distribution(self, df):
        """Plot distribution of sentiments in dataset"""
        plt.figure(figsize=(12, 5))

        # Count plot
        plt.subplot(1, 2, 1)
        ax1 = sns.countplot(data=df, x='sentiment', palette='viridis')
        plt.title('Sentiment Distribution', fontsize=14, fontweight='bold')
        plt.ylabel('Count')

        # Add count labels on bars
        for p in ax1.patches:
            ax1.annotate(f'{int(p.get_height())}',
                         (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='bottom', fontweight='bold')

        # Pie chart
        plt.subplot(1, 2, 2)
        sentiment_counts = df['sentiment'].value_counts()
        colors = ['#FF6B6B', '#4ECDC4'] if len(sentiment_counts) == 2 else plt.cm.viridis(range(len(sentiment_counts)))
        plt.pie(sentiment_counts.values, labels=sentiment_counts.index,
                autopct='%1.1f%%', startangle=90, colors=colors)
        plt.title('Sentiment Percentage', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.show()

    def create_wordcloud(self, df):
        """Generate word clouds for each sentiment"""
        # Get unique sentiments
        sentiments = df['sentiment'].unique()
        n_sentiments = len(sentiments)

        fig, axes = plt.subplots(1, n_sentiments, figsize=(6 * n_sentiments, 6))

        # Handle case where there's only one sentiment
        if n_sentiments == 1:
            axes = [axes]

        colors = ['Reds', 'Greens'] if n_sentiments == 2 else ['Reds', 'Greys', 'Greens']

        for i, sentiment in enumerate(sentiments):
            # Combine all text for this sentiment
            text_data = ' '.join(df[df['sentiment'] == sentiment]['cleaned_text'])

            if text_data.strip():  # Check if there's text to process
                try:
                    wordcloud = WordCloud(width=400, height=400,
                                          background_color='white',
                                          colormap=colors[i] if i < len(colors) else 'viridis',
                                          max_words=100,
                                          relative_scaling=0.5,
                                          min_font_size=10).generate(text_data)

                    axes[i].imshow(wordcloud, interpolation='bilinear')
                    axes[i].set_title(f'{sentiment.capitalize()} Words',
                                      fontsize=14, fontweight='bold')
                    axes[i].axis('off')
                except Exception as e:
                    print(f"⚠️ Could not generate wordcloud for {sentiment}: {str(e)}")
                    axes[i].text(0.5, 0.5, f'No words for\n{sentiment}',
                                 ha='center', va='center', transform=axes[i].transAxes)
                    axes[i].axis('off')

        plt.tight_layout()
        plt.show()

    def plot_model_comparison(self, results):
        """Compare model performance"""
        model_names = list(results.keys())
        accuracies = [results[model]['accuracy'] for model in model_names]

        plt.figure(figsize=(10, 6))

        # Create colors for bars
        colors = plt.cm.viridis(range(len(model_names)))

        # Bar plot
        bars = plt.bar(model_names, accuracies, color=colors)
        plt.title('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)

        # Add accuracy values on top of bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{acc:.3f}', ha='center', fontweight='bold')

        # Add grid for better readability
        plt.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot confusion matrix for model evaluation"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))

        # Create labels based on unique values
        unique_labels = sorted(list(set(y_true)))
        if len(unique_labels) == 2:
            labels = ['Negative', 'Positive']
        else:
            labels = [f'Class {i}' for i in unique_labels]

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels,
                    yticklabels=labels,
                    cbar_kws={'label': 'Count'})
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.show()

    def plot_text_length_distribution(self, df):
        """Plot distribution of text lengths"""
        plt.figure(figsize=(12, 4))

        # Original length distribution
        plt.subplot(1, 2, 1)
        plt.hist(df['original_length'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Original Review Length Distribution')
        plt.xlabel('Character Count')
        plt.ylabel('Frequency')
        plt.grid(alpha=0.3)

        # Word count distribution
        plt.subplot(1, 2, 2)
        plt.hist(df['word_count'], bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
        plt.title('Word Count Distribution')
        plt.xlabel('Word Count')
        plt.ylabel('Frequency')
        plt.grid(alpha=0.3)

        plt.tight_layout()
        plt.show()
