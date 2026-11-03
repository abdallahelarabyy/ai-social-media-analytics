"""
NLP Analysis Script - Phase 3
Performs AI/ML analysis on processed social media data
"""

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
import numpy as np
import nltk
from pathlib import Path
from datetime import datetime
import json
import sys
import warnings
warnings.filterwarnings('ignore')

# The console output uses emojis; on Windows a redirected stdout defaults to a
# legacy code page and would raise UnicodeEncodeError, so force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Sentiment Analysis

# Topic Modeling

# ML for Engagement Prediction

# Download required NLTK data
for resource, path in [('punkt', 'tokenizers/punkt'),
                       ('punkt_tab', 'tokenizers/punkt_tab'),  # required by nltk >= 3.9
                       ('stopwords', 'corpora/stopwords')]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


class SocialMediaAnalyzer:
    """Comprehensive AI/ML analyzer for social media data"""

    def __init__(self, data_path):
        """
        Initialize analyzer with processed data

        Args:
            data_path (str): Path to processed CSV file
        """
        print(f"\n{'='*70}")
        print(f"🤖 AI-Powered Social Media Analytics - Phase 3")
        print(f"{'='*70}")
        print(f"📂 Loading data from: {data_path}")

        self.df = pd.read_csv(data_path)
        self.data_path = data_path
        self.vader = SentimentIntensityAnalyzer()
        self.results = {}

        print(f"✅ Loaded {len(self.df)} records")
        print(f"📊 Columns: {', '.join(self.df.columns.tolist())}\n")

    def analyze_sentiment(self):
        """
        Perform sentiment analysis using VADER and TextBlob
        Returns sentiment scores and classifications
        """
        print(f"{'='*70}")
        print(f"💭 Step 1: Sentiment Analysis")
        print(f"{'='*70}")

        sentiments = []
        vader_scores = []
        textblob_scores = []

        for text in self.df['text_cleaned']:
            # VADER Sentiment (better for social media)
            vader_result = self.vader.polarity_scores(text)
            vader_scores.append(vader_result['compound'])

            # TextBlob Sentiment (backup method)
            blob = TextBlob(text)
            textblob_scores.append(blob.sentiment.polarity)

            # Classify based on VADER compound score
            if vader_result['compound'] >= 0.05:
                sentiment = 'positive'
            elif vader_result['compound'] <= -0.05:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'

            sentiments.append(sentiment)

        # Add to dataframe
        self.df['sentiment'] = sentiments
        self.df['vader_score'] = vader_scores
        self.df['textblob_score'] = textblob_scores

        # Calculate statistics
        sentiment_counts = self.df['sentiment'].value_counts()
        sentiment_percentages = (
            sentiment_counts / len(self.df) * 100).round(2)

        print(f"\n📈 Sentiment Distribution:")
        for sentiment, count in sentiment_counts.items():
            percentage = sentiment_percentages[sentiment]
            print(f"   {sentiment.capitalize()}: {count} ({percentage}%)")

        print(f"\n📊 Average Sentiment Scores:")
        print(f"   VADER: {np.mean(vader_scores):.3f} (range: -1 to 1)")
        print(f"   TextBlob: {np.mean(textblob_scores):.3f} (range: -1 to 1)")

        # Store results
        self.results['sentiment_analysis'] = {
            'distribution': sentiment_counts.to_dict(),
            'percentages': sentiment_percentages.to_dict(),
            'avg_vader_score': float(np.mean(vader_scores)),
            'avg_textblob_score': float(np.mean(textblob_scores))
        }

        print(f"✅ Sentiment analysis complete!\n")
        return self.df

    def extract_topics(self, n_topics=5, n_words=10):
        """
        Perform topic modeling using LDA (Latent Dirichlet Allocation)

        Args:
            n_topics (int): Number of topics to extract
            n_words (int): Number of top words per topic
        """
        print(f"{'='*70}")
        print(f"🔍 Step 2: Topic Modeling (LDA)")
        print(f"{'='*70}")
        print(
            f"⚙️  Extracting {n_topics} topics with {n_words} keywords each...\n")

        # Prepare text data
        texts = self.df['text_cleaned'].tolist()

        # Vectorize using CountVectorizer
        vectorizer = CountVectorizer(
            max_features=1000,
            stop_words='english',
            max_df=0.8,
            min_df=2
        )

        doc_term_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        # Apply LDA
        lda_model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=20
        )

        lda_model.fit(doc_term_matrix)

        # Extract topics
        topics = []
        print(f"📋 Discovered Topics:\n")

        for topic_idx, topic in enumerate(lda_model.components_):
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_indices]

            topic_data = {
                'topic_id': topic_idx + 1,
                'keywords': top_words,
                'keyword_string': ', '.join(top_words)
            }
            topics.append(topic_data)

            print(f"   Topic {topic_idx + 1}: {', '.join(top_words[:7])}")

        # Assign dominant topic to each document
        doc_topics = lda_model.transform(doc_term_matrix)
        self.df['dominant_topic'] = doc_topics.argmax(axis=1) + 1
        self.df['topic_confidence'] = doc_topics.max(axis=1)

        print(f"\n✅ Topic modeling complete!\n")

        # Store results
        self.results['topic_modeling'] = {
            'n_topics': n_topics,
            'topics': topics
        }

        return topics

    def extract_keywords(self, n_keywords=20):
        """
        Extract top keywords using TF-IDF

        Args:
            n_keywords (int): Number of top keywords to extract
        """
        print(f"{'='*70}")
        print(f"🔑 Step 3: Keyword Extraction (TF-IDF)")
        print(f"{'='*70}")

        # TF-IDF Vectorization
        tfidf = TfidfVectorizer(
            max_features=n_keywords,
            stop_words='english',
            ngram_range=(1, 2)  # Include bigrams
        )

        tfidf_matrix = tfidf.fit_transform(self.df['text_cleaned'])
        feature_names = tfidf.get_feature_names_out()

        # Calculate average TF-IDF scores
        avg_scores = tfidf_matrix.mean(axis=0).A1
        keywords_scores = list(zip(feature_names, avg_scores))
        keywords_scores.sort(key=lambda x: x[1], reverse=True)

        print(f"\n📊 Top {n_keywords} Keywords:\n")

        keywords_list = []
        for i, (keyword, score) in enumerate(keywords_scores[:n_keywords], 1):
            print(f"   {i:2d}. {keyword:25s} (score: {score:.4f})")
            keywords_list.append({'keyword': keyword, 'score': float(score)})

        print(f"\n✅ Keyword extraction complete!\n")

        # Store results
        self.results['keyword_extraction'] = {
            'n_keywords': n_keywords,
            'keywords': keywords_list
        }

        return keywords_list

    def predict_engagement(self):
        """
        Build ML model to predict engagement based on content features
        """
        print(f"{'='*70}")
        print(f"🎯 Step 4: Engagement Prediction (ML Model)")
        print(f"{'='*70}")

        # Feature engineering
        self.df['text_length'] = self.df['text_cleaned'].str.len()
        self.df['word_count'] = self.df['text_cleaned'].str.split().str.len()
        self.df['char_per_word'] = self.df['text_length'] / \
            (self.df['word_count'] + 1)

        # Features for ML model
        feature_cols = [
            'vader_score', 'textblob_score',
            'text_length', 'word_count', 'char_per_word',
            'dominant_topic', 'topic_confidence'
        ]

        X = self.df[feature_cols]
        y = self.df['engagement_total']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train Random Forest model
        print(f"⚙️  Training Random Forest Regressor...\n")

        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Evaluate
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        print(f"📈 Model Performance:")
        print(f"   R² Score: {r2:.3f}")
        print(f"   RMSE: {rmse:.2f}")
        print(f"   Mean Actual Engagement: {y_test.mean():.2f}")
        print(f"   Mean Predicted Engagement: {y_pred.mean():.2f}")

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\n🎯 Feature Importance:")
        for _, row in feature_importance.iterrows():
            print(f"   {row['feature']:20s}: {row['importance']:.3f}")

        # Add predictions to dataframe
        self.df['predicted_engagement'] = model.predict(X)

        print(f"\n✅ Engagement prediction complete!\n")

        # Store results
        self.results['engagement_prediction'] = {
            'r2_score': float(r2),
            'rmse': float(rmse),
            'mean_actual': float(y_test.mean()),
            'mean_predicted': float(y_pred.mean()),
            'feature_importance': feature_importance.to_dict('records')
        }

        return model

    def generate_insights(self):
        """Generate human-readable insights from analysis"""
        print(f"{'='*70}")
        print(f"💡 Step 5: Generating Insights")
        print(f"{'='*70}\n")

        insights = []

        # Sentiment insights
        sent_dist = self.results['sentiment_analysis']['distribution']
        dominant_sentiment = max(sent_dist, key=sent_dist.get)
        insights.append(
            f"🎭 Overall sentiment is predominantly {dominant_sentiment.upper()} ({self.results['sentiment_analysis']['percentages'][dominant_sentiment]}%)")

        # Engagement insights
        top_engaged = self.df.nlargest(3, 'engagement_total')
        avg_engagement = self.df['engagement_total'].mean()
        insights.append(
            f"📊 Average engagement: {avg_engagement:.0f} interactions per post")
        insights.append(
            f"🔥 Top post received {top_engaged.iloc[0]['engagement_total']:.0f} total interactions")

        # Topic insights
        topic_dist = self.df['dominant_topic'].value_counts()
        most_common_topic = topic_dist.index[0]
        insights.append(
            f"📋 Most common topic: Topic #{most_common_topic} ({topic_dist.iloc[0]} posts)")

        # Language insights
        lang_dist = self.df['language'].value_counts()
        insights.append(
            f"🌍 Languages detected: {len(lang_dist)} ({', '.join(lang_dist.head(3).index.tolist())})")

        # Sentiment-Engagement correlation
        positive_eng = self.df[self.df['sentiment']
                               == 'positive']['engagement_total'].mean()
        negative_eng = self.df[self.df['sentiment']
                               == 'negative']['engagement_total'].mean()

        if positive_eng > negative_eng:
            insights.append(
                f"✨ Positive posts get {((positive_eng/negative_eng - 1) * 100):.1f}% more engagement than negative ones")

        print("🔍 Key Insights:\n")
        for i, insight in enumerate(insights, 1):
            print(f"   {i}. {insight}")

        self.results['insights'] = insights

        print(f"\n✅ Insights generation complete!\n")

        return insights

    def save_results(self):
        """Save all analysis results to files"""
        print(f"{'='*70}")
        print(f"💾 Saving Results")
        print(f"{'='*70}")

        # Create analysis directory
        analysis_dir = Path('data/analysis')
        analysis_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save enriched dataframe
        output_csv = analysis_dir / f'analyzed_data_{timestamp}.csv'
        self.df.to_csv(output_csv, index=False)
        print(f"📊 Analyzed data saved to: {output_csv}")

        # Save JSON results
        output_json = analysis_dir / f'analysis_results_{timestamp}.json'
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"📄 Analysis results saved to: {output_json}")

        # Save summary report
        output_report = analysis_dir / f'analysis_report_{timestamp}.txt'
        with open(output_report, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("AI-POWERED SOCIAL MEDIA ANALYTICS REPORT\n")
            f.write("="*70 + "\n\n")
            f.write(
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Data Source: {self.data_path}\n")
            f.write(f"Total Records Analyzed: {len(self.df)}\n\n")

            f.write("KEY INSIGHTS:\n")
            f.write("-" * 70 + "\n")
            for i, insight in enumerate(self.results.get('insights', []), 1):
                f.write(f"{i}. {insight}\n")

            f.write("\n" + "="*70 + "\n")

        print(f"📝 Summary report saved to: {output_report}")
        print(f"\n✅ All results saved successfully!\n")

        return {
            'csv': str(output_csv),
            'json': str(output_json),
            'report': str(output_report)
        }

    def run_complete_analysis(self):
        """Run all analysis steps in sequence"""
        print(f"\n{'='*70}")
        print(f"🚀 Starting Complete AI/ML Analysis Pipeline")
        print(f"{'='*70}\n")

        # Step 1: Sentiment Analysis
        self.analyze_sentiment()

        # Step 2: Topic Modeling
        self.extract_topics(n_topics=5, n_words=10)

        # Step 3: Keyword Extraction
        self.extract_keywords(n_keywords=20)

        # Step 4: Engagement Prediction
        self.predict_engagement()

        # Step 5: Generate Insights
        self.generate_insights()

        # Step 6: Save Results
        saved_files = self.save_results()

        print(f"{'='*70}")
        print(f"🎉 ANALYSIS COMPLETE!")
        print(f"{'='*70}\n")
        print(f"📁 Output files:")
        for file_type, file_path in saved_files.items():
            print(f"   {file_type.upper()}: {file_path}")

        print(f"\n{'='*70}\n")

        return self.results


def main():
    """Main execution function"""
    # Find the most recent processed file
    processed_dir = Path('data/processed')

    if not processed_dir.exists():
        print("❌ Error: data/processed/ directory not found")
        print("   Please run data_fetch.py first to collect data")
        return

    csv_files = list(processed_dir.glob('*.csv'))

    if not csv_files:
        print("❌ Error: No processed CSV files found")
        print("   Please run data_fetch.py first to collect data")
        return

    # Use the most recent file
    latest_file = max(csv_files, key=lambda p: p.stat().st_mtime)

    print(f"\n📂 Using data file: {latest_file.name}")

    # Run analysis
    analyzer = SocialMediaAnalyzer(str(latest_file))
    results = analyzer.run_complete_analysis()

    return results


if __name__ == "__main__":
    main()
