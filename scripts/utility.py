"""
Data Processing Utility - Phase 2
Cleans and structures raw social media data for ML analysis
"""

import json
import pandas as pd
import re
from pathlib import Path
from datetime import datetime


class DataProcessor:
    """Handles cleaning and structuring of raw social media data"""

    @staticmethod
    def clean_text(text):
        """
        Clean text data by removing noise

        Args:
            text (str): Raw text from social media post

        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove mentions (@username)
        text = re.sub(r'@\w+', '', text)

        # Remove hashtags symbols but keep the text
        text = re.sub(r'#', '', text)

        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)

        # Remove special characters (emojis, symbols) but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?-]', '', text)

        # Remove extra whitespace (last, so removed characters leave no double spaces)
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    @staticmethod
    def parse_reddit_data(raw_data):
        """
        Parse Reddit raw JSON data into structured format

        Args:
            raw_data (dict): Raw Reddit data

        Returns:
            list: List of dictionaries with structured post data
        """
        structured_data = []

        # Get posts data
        posts = raw_data.get('data', [])

        for post in posts:
            # Structure the data
            structured_post = {
                'post_id': post.get('post_id'),
                'title': post.get('title', ''),
                'text': post.get('text', ''),
                'text_cleaned': DataProcessor.clean_text(post.get('text', '')),
                'created_at': post.get('created_at'),
                'author_username': post.get('author', 'unknown'),
                'subreddit': post.get('subreddit', 'unknown'),
                'url': post.get('url'),
                'score': post.get('score', 0),
                'upvote_ratio': post.get('upvote_ratio', 0),
                'num_comments': post.get('num_comments', 0),
                'is_self': post.get('is_self', False),
                'link_flair_text': post.get('link_flair_text', ''),
                'engagement_total': post.get('engagement_total', 0)
            }

            structured_data.append(structured_post)

        return structured_data

    @staticmethod
    def parse_instagram_data(raw_data):
        """
        Parse Instagram raw JSON data into structured format

        Args:
            raw_data (dict): Raw Instagram data

        Returns:
            list: List of dictionaries with structured post data
        """
        structured_data = []

        # Get posts data
        posts = raw_data.get('data', [])

        for post in posts:
            # Structure the data
            structured_post = {
                'post_id': post.get('post_id'),
                'text': post.get('caption', ''),
                'text_cleaned': DataProcessor.clean_text(post.get('caption', '')),
                'created_at': post.get('created_at'),
                'author_username': post.get('owner_username', 'unknown'),
                'author_id': str(post.get('owner_id', 'unknown')),
                'url': post.get('url'),
                'media_type': post.get('media_type', 'unknown'),
                'location': post.get('location'),
                'like_count': post.get('likes', 0),
                'comment_count': post.get('comments', 0),
                'engagement_total': post.get('engagement_total', 0),
                'hashtags': ', '.join(post.get('hashtags', [])),
                'mentions': ', '.join(post.get('mentions', []))
            }

            structured_data.append(structured_post)

        return structured_data

    @staticmethod
    def parse_twitter_data(raw_data):
        """
        Parse Twitter raw JSON data into structured format

        Args:
            raw_data (dict): Raw Twitter API response

        Returns:
            list: List of dictionaries with structured tweet data
        """
        structured_data = []

        # Get tweets data
        tweets = raw_data.get('data', [])

        # Get users data for mapping
        users = raw_data.get('includes', {}).get('users', [])
        user_map = {user['id']: user for user in users} if users else {}

        for tweet in tweets:
            # Get user info
            author_id = tweet.get('author_id')
            user_info = user_map.get(author_id, {})

            # Extract public metrics
            metrics = tweet.get('public_metrics', {})

            # Structure the data
            structured_tweet = {
                'tweet_id': tweet.get('id'),
                'text': tweet.get('text', ''),
                'text_cleaned': DataProcessor.clean_text(tweet.get('text', '')),
                'created_at': tweet.get('created_at'),
                'author_id': author_id,
                'author_username': user_info.get('username', 'unknown'),
                'author_name': user_info.get('name', 'unknown'),
                'author_verified': user_info.get('verified', False),
                'language': tweet.get('lang', 'unknown'),
                'retweet_count': metrics.get('retweet_count', 0),
                'reply_count': metrics.get('reply_count', 0),
                'like_count': metrics.get('like_count', 0),
                'quote_count': metrics.get('quote_count', 0),
                'engagement_total': (
                    metrics.get('retweet_count', 0) +
                    metrics.get('reply_count', 0) +
                    metrics.get('like_count', 0) +
                    metrics.get('quote_count', 0)
                )
            }

            structured_data.append(structured_tweet)

        return structured_data

    @staticmethod
    def preprocess_data(raw_data_path, output_data_path=None):
        """
        Main preprocessing function: Load raw data, clean it, and save as CSV

        Args:
            raw_data_path (str): Path to raw JSON file in data/raw/
            output_data_path (str, optional): Path to save processed CSV

        Returns:
            str: Path to saved processed file, or None if error
        """
        try:
            print(f"\n{'='*60}")
            print(f"🔄 Starting Data Preprocessing")
            print(f"{'='*60}")
            print(f"📂 Input file: {raw_data_path}")

            # Load raw data
            with open(raw_data_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)

            # Check if data is valid
            if 'error' in raw_data:
                print(f"❌ Error in raw data: {raw_data['error']}")
                return None

            # Parse data based on platform (detect from filename)
            if 'twitter' in str(raw_data_path).lower():
                structured_data = DataProcessor.parse_twitter_data(raw_data)
            elif 'instagram' in str(raw_data_path).lower():
                structured_data = DataProcessor.parse_instagram_data(raw_data)
            elif 'reddit' in str(raw_data_path).lower():
                structured_data = DataProcessor.parse_reddit_data(raw_data)
            else:
                print(f"⚠️ Unknown platform, attempting generic parsing")
                structured_data = []

            if not structured_data:
                print(f"⚠️ No data to process")
                return None

            # Convert to DataFrame
            df = pd.DataFrame(structured_data)

            # Additional cleaning
            # Remove duplicates based on platform-specific ID
            id_column = 'tweet_id' if 'tweet_id' in df.columns else 'post_id'
            if id_column in df.columns:
                df = df.drop_duplicates(subset=[id_column], keep='first')

            # Remove rows with empty cleaned text
            df = df[df['text_cleaned'].str.len() > 0]

            # Sort by created_at
            df = df.sort_values('created_at', ascending=False)

            # Reset index
            df = df.reset_index(drop=True)

            print(f"✅ Processed {len(df)} records")
            print(f"📊 Columns: {', '.join(df.columns.tolist())}")

            # Generate output path if not provided
            if output_data_path is None:
                # Create data/processed directory if it doesn't exist
                processed_dir = Path('data/processed')
                processed_dir.mkdir(parents=True, exist_ok=True)

                # Generate filename from input filename
                input_filename = Path(raw_data_path).stem
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_filename = f"{input_filename}_processed_{timestamp}.csv"
                output_data_path = processed_dir / output_filename

            # Save to CSV
            df.to_csv(output_data_path, index=False, encoding='utf-8')
            print(f"💾 Saved processed data to: {output_data_path}")

            # Print sample statistics
            print(f"\n📈 Data Statistics:")
            print(f"   - Total records: {len(df)}")
            print(f"   - Unique authors: {df['author_username'].nunique()}")

            if 'language' in df.columns:
                print(f"   - Languages: {df['language'].unique().tolist()}")
            if 'media_type' in df.columns:
                print(
                    f"   - Media types: {df['media_type'].unique().tolist()}")

            print(
                f"   - Date range: {df['created_at'].min()} to {df['created_at'].max()}")
            print(f"   - Avg engagement: {df['engagement_total'].mean():.2f}")

            print(f"\n{'='*60}")
            print(f"✅ Preprocessing Complete!")
            print(f"{'='*60}\n")

            return str(output_data_path)

        except FileNotFoundError:
            print(f"❌ Error: File not found - {raw_data_path}")
            return None
        except json.JSONDecodeError:
            print(f"❌ Error: Invalid JSON in file - {raw_data_path}")
            return None
        except Exception as e:
            print(f"❌ Unexpected error during preprocessing: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


def process_all_raw_files():
    """
    Utility function to process all raw files in data/raw/
    Useful for batch processing
    """
    raw_dir = Path('data/raw')

    if not raw_dir.exists():
        print("❌ data/raw/ directory not found")
        return

    json_files = list(raw_dir.glob('*.json'))

    if not json_files:
        print("⚠️ No JSON files found in data/raw/")
        return

    print(f"📁 Found {len(json_files)} raw data files")

    for json_file in json_files:
        print(f"\n{'='*60}")
        print(f"Processing: {json_file.name}")
        DataProcessor.preprocess_data(str(json_file))


if __name__ == "__main__":
    # If run directly, process all raw files
    process_all_raw_files()
