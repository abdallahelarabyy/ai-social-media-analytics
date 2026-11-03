# AI Social Media Analytics

[![tests](https://github.com/abdallahelarabyy/ai-social-media-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/abdallahelarabyy/ai-social-media-analytics/actions/workflows/tests.yml)

An end-to-end pipeline and web dashboard that collects social media posts, analyzes them with NLP and machine learning, and shows the results as live insights.

Enter a keyword in the dashboard. The app fetches recent posts from Twitter/X, cleans them, and then runs sentiment analysis, topic modeling, keyword extraction and engagement prediction on them.

## Features

- **Data collection** from the Twitter/X API v2 (Tweepy) and Reddit (PRAW)
- **Text preprocessing** removes URLs, @mentions, hashtag symbols, HTML and special characters, and normalizes engagement metrics
- **Sentiment analysis** with VADER (which sets the positive, neutral or negative label) and TextBlob polarity scores
- **Topic modeling** with Latent Dirichlet Allocation (scikit-learn)
- **Keyword extraction** with TF-IDF
- **Engagement prediction** with a Random Forest regressor and feature importances
- **Automatic insights**, such as the dominant sentiment, top post, most common topic and sentiment vs. engagement
- **FastAPI backend** with a JavaScript dashboard and a one-click "collect & analyze" job that runs in the background

## Architecture

```text
Twitter/X API ─┐
               ├─► scripts/data_fetch.py ──► data/raw/*.json
Reddit API ────┘
                       │
                       ▼
               scripts/utility.py (clean + normalize) ──► data/processed/*.csv
                       │
                       ▼
               scripts/nlp_analysis.py
               (sentiment · LDA topics · TF-IDF keywords · engagement model)
                       │
                       ▼
               data/analysis/*.json, *.csv, *.txt
                       │
                       ▼
               app/main.py (FastAPI) ──► templates/index.html + static/ (dashboard)
```

## Getting Started

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API credentials

```bash
cp .env.example .env
```

Fill in `TWITTER_BEARER_TOKEN` and/or the Reddit credentials in `.env`. The `.env` file is git-ignored, so never commit it.

### 3. Run the dashboard

From the project root:

```bash
uvicorn app.main:app --reload
```

Open <http://localhost:8000>. Enter a keyword and start a collection. When the background job finishes, the dashboard fills in.

### Running the pipeline from the command line

```bash
python scripts/data_fetch.py     # collect + preprocess (choose Twitter, Reddit or both)
python scripts/nlp_analysis.py   # analyze the most recent processed file
```

### Running the tests

```bash
pip install pytest httpx
pytest
```

The tests run the full pipeline (preprocessing, sentiment, topics, keywords, engagement model) on synthetic posts. They also test the API against the sample results, so no social media credentials are needed.

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Dashboard |
| GET | `/api/health` | Health check |
| POST | `/api/collect/twitter?keyword=AI&limit=100` | Start background collection and analysis |
| POST | `/api/analyze` | Re-run analysis on the latest processed data |
| GET | `/api/analysis/latest` | Full results of the latest analysis |
| GET | `/api/stats/summary` | Summary numbers for the dashboard cards |
| GET | `/api/sentiment/distribution` | Sentiment counts, percentages and average scores |
| GET | `/api/topics` | LDA topics and their top words |
| GET | `/api/keywords` | Top TF-IDF keywords |
| GET | `/api/data/analyzed` | Analyzed posts (first 100) |

Interactive API docs are at <http://localhost:8000/docs>.

## Sample Output

`data/analysis/` includes the aggregate results of a sample run on 96 tweets for the keyword "AI":

```text
1. Overall sentiment is predominantly NEUTRAL (51.04%)
2. Average engagement: 683 interactions per post
3. Most common topic: Topic #1 (63 posts)
4. Languages detected: 11 (en, ja, pt)
5. Positive posts get 11.0% more engagement than negative ones
```

The raw posts are not included in the repository because they contain other users' content. Run a collection to generate your own data.

## Project Structure

```
├── app/
│   └── main.py            # FastAPI backend
├── scripts/
│   ├── data_fetch.py      # Twitter/X + Reddit collection
│   ├── utility.py         # Cleaning and normalization
│   └── nlp_analysis.py    # Sentiment, topics, keywords, engagement model
├── templates/index.html   # Dashboard page
├── static/                # Dashboard JS + CSS
├── data/analysis/         # Sample aggregate results
├── tests/                 # Pytest suite (runs on GitHub Actions)
├── requirements.txt
└── .env.example
```

## Tech Stack

Python · FastAPI · pandas · scikit-learn · NLTK · VADER · TextBlob · Tweepy · PRAW · JavaScript
