"""
Data Fetching Script - Phase 2 (Enhanced with Instagram)
Connects to social media APIs and saves raw data to data/raw/
"""

import os
import json
import tweepy
import praw
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path
import sys

# The console output uses emojis; on Windows a redirected stdout defaults to a
# legacy code page and would raise UnicodeEncodeError, so force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# Load environment variables
load_dotenv()


class SocialMediaFetcher:
    """Handles fetching data from various social media platforms"""

    def __init__(self):
        """Initialize API clients with credentials from .env"""
        # Twitter credentials
        self.twitter_bearer_token = os.getenv('TWITTER_BEARER_TOKEN')

        # Reddit credentials
        self.reddit_client_id = os.getenv('REDDIT_CLIENT_ID')
        self.reddit_client_secret = os.getenv('REDDIT_CLIENT_SECRET')
        self.reddit_user_agent = os.getenv(
            'REDDIT_USER_AGENT', 'AI-Analytics-Bot/1.0')

        # General settings
        self.data_limit = int(os.getenv('DATA_FETCH_LIMIT', 100))
        self.search_keywords = os.getenv('SEARCH_KEYWORDS', 'AI').split(',')

        # Initialize Twitter client
        if self.twitter_bearer_token:
            self.twitter_client = tweepy.Client(
                bearer_token=self.twitter_bearer_token)
            print("✅ Twitter client initialized")
        else:
            self.twitter_client = None
            print("⚠️  Warning: Twitter credentials not found in .env")

        # Initialize Reddit client
        self._init_reddit()

    def _init_reddit(self):
        """Initialize Reddit client"""
        try:
            if self.reddit_client_id and self.reddit_client_secret:
                self.reddit_client = praw.Reddit(
                    client_id=self.reddit_client_id,
                    client_secret=self.reddit_client_secret,
                    user_agent=self.reddit_user_agent
                )
                print("✅ Reddit client initialized")
            else:
                self.reddit_client = None
                print("⚠️  Warning: Reddit credentials not found in .env")
        except Exception as e:
            print(f"⚠️  Reddit initialization failed: {str(e)}")
            self.reddit_client = None

    def fetch_twitter_data(self, query, max_results=100):
        """
        Fetch tweets from Twitter API v2

        Args:
            query (str): Search query
            max_results (int): Maximum number of tweets to fetch (10-100)

        Returns:
            dict: Raw API response
        """
        if not self.twitter_client:
            return {"error": "Twitter client not initialized"}

        try:
            print(f"🔍 Fetching Twitter data for query: '{query}'")

            # Fetch tweets using Twitter API v2
            tweets = self.twitter_client.search_recent_tweets(
                query=query,
                # API limit is 100 per request
                max_results=min(max_results, 100),
                tweet_fields=['created_at',
                              'public_metrics', 'author_id', 'lang'],
                expansions=['author_id'],
                user_fields=['username', 'name', 'verified']
            )

            if not tweets.data:
                print(f"⚠️  No tweets found for query: '{query}'")
                return {"data": [], "meta": {"result_count": 0}}

            # Convert to serializable format
            raw_data = {
                "data": [tweet.data for tweet in tweets.data],
                "includes": {
                    "users": [user.data for user in tweets.includes.get('users', [])]
                } if tweets.includes else {},
                "meta": tweets.meta
            }

            print(f"✅ Successfully fetched {len(tweets.data)} tweets")
            return raw_data

        except tweepy.TweepyException as e:
            print(f"❌ Twitter API Error: {str(e)}")
            return {"error": str(e)}
        except Exception as e:
            print(f"❌ Unexpected Error: {str(e)}")
            return {"error": str(e)}

    def fetch_reddit_data(self, query, max_posts=100, subreddit='all'):
        """
        Fetch Reddit posts by search query

        Args:
            query (str): Search query
            max_posts (int): Maximum number of posts to fetch
            subreddit (str): Subreddit to search (default: 'all')

        Returns:
            dict: Raw Reddit data
        """
        if not self.reddit_client:
            return {"error": "Reddit client not initialized"}

        try:
            print(
                f"🔍 Fetching Reddit data for query: '{query}' in r/{subreddit}")

            posts_data = []

            # Search posts
            subreddit_obj = self.reddit_client.subreddit(subreddit)

            for submission in subreddit_obj.search(query, limit=max_posts, sort='hot'):
                try:
                    post_info = {
                        'post_id': submission.id,
                        'title': submission.title,
                        'text': submission.selftext if submission.selftext else submission.title,
                        'url': f"https://reddit.com{submission.permalink}",
                        'created_at': datetime.fromtimestamp(submission.created_utc).isoformat(),
                        'author': str(submission.author) if submission.author else '[deleted]',
                        'subreddit': submission.subreddit.display_name,
                        'score': submission.score,
                        'upvote_ratio': submission.upvote_ratio,
                        'num_comments': submission.num_comments,
                        'is_self': submission.is_self,
                        'link_flair_text': submission.link_flair_text,
                        'engagement_total': submission.score + submission.num_comments
                    }

                    posts_data.append(post_info)

                    # Progress indicator
                    if len(posts_data) % 25 == 0:
                        print(
                            f"   Fetched {len(posts_data)}/{max_posts} posts...")

                except Exception as e:
                    print(f"   ⚠️  Error processing post: {str(e)}")
                    continue

            raw_data = {
                "query": query,
                "subreddit": subreddit,
                "data": posts_data,
                "meta": {
                    "result_count": len(posts_data),
                    "fetched_at": datetime.now().isoformat()
                }
            }

            print(f"✅ Successfully fetched {len(posts_data)} Reddit posts")
            return raw_data

        except Exception as e:
            print(f"❌ Reddit API Error: {str(e)}")
            return {"error": str(e)}

    def save_raw_data(self, data, platform='twitter'):
        """
        Save raw API response to data/raw/ directory

        Args:
            data (dict): Raw API response
            platform (str): Platform name (twitter, instagram, reddit, etc.)

        Returns:
            str: Path to saved file
        """
        # Create data/raw directory if it doesn't exist
        raw_dir = Path('data/raw')
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Generate timestamped filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{platform}_raw_{timestamp}.json"
        filepath = raw_dir / filename

        # Save raw data as JSON
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)

            print(f"💾 Raw data saved to: {filepath}")
            return str(filepath)

        except Exception as e:
            print(f"❌ Error saving raw data: {str(e)}")
            return None


def main():
    """Main execution function"""
    print("=" * 60)
    print("🚀 Starting Data Collection - Phase 2")
    print("=" * 60)

    # Initialize fetcher
    fetcher = SocialMediaFetcher()

    # Ask user which platform to fetch from
    print("\n📊 Select platform to fetch data from:")
    print("   1. Twitter (if rate limit available)")
    print("   2. Reddit (recommended - no rate limits)")
    print("   3. Both")

    choice = input("\nEnter choice (1/2/3) [default: 2]: ").strip() or "2"

    # Process Twitter
    if choice in ["1", "3"]:
        print("\n" + "=" * 60)
        print("🐦 TWITTER DATA COLLECTION")
        print("=" * 60)

        for keyword in fetcher.search_keywords:
            keyword = keyword.strip()
            print(f"\n📊 Processing keyword: '{keyword}'")

            # Fetch data
            raw_data = fetcher.fetch_twitter_data(
                query=keyword,
                max_results=fetcher.data_limit
            )

            # Save raw data
            if raw_data and 'error' not in raw_data:
                saved_path = fetcher.save_raw_data(
                    raw_data, platform='twitter')

                if saved_path:
                    print(
                        f"✅ Successfully saved raw data for keyword: '{keyword}'")

                    # Import and call preprocessing
                    from utility import DataProcessor
                    processed_path = DataProcessor.preprocess_data(saved_path)

                    if processed_path:
                        print(
                            f"🎉 Complete pipeline success for keyword: '{keyword}'")
            else:
                print(f"⚠️  Failed to fetch data for keyword: '{keyword}'")

    # Process Reddit
    if choice in ["2", "3"]:
        print("\n" + "=" * 60)
        print("🔥 REDDIT DATA COLLECTION")
        print("=" * 60)

        for keyword in fetcher.search_keywords:
            keyword = keyword.strip()
            print(f"\n📊 Processing keyword: '{keyword}'")

            # Fetch data from multiple relevant subreddits
            raw_data = fetcher.fetch_reddit_data(
                query=keyword,
                max_posts=fetcher.data_limit,
                subreddit='all'  # Search across all subreddits
            )

            # Save raw data
            if raw_data and 'error' not in raw_data:
                saved_path = fetcher.save_raw_data(raw_data, platform='reddit')

                if saved_path:
                    print(
                        f"✅ Successfully saved raw data for keyword: '{keyword}'")

                    # Import and call preprocessing
                    from utility import DataProcessor
                    processed_path = DataProcessor.preprocess_data(saved_path)

                    if processed_path:
                        print(
                            f"🎉 Complete pipeline success for keyword: '{keyword}'")
            else:
                print(f"⚠️  Failed to fetch data for keyword: '{keyword}'")

    print("\n" + "=" * 60)
    print("✅ Data Collection Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
