"""
FastAPI Backend - AI-Powered Social Media Analytics Dashboard
Provides REST API endpoints for dashboard frontend
"""

from scripts.nlp_analysis import SocialMediaAnalyzer
from scripts.data_fetch import SocialMediaFetcher
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path
import json
import sys
from datetime import datetime
import pandas as pd

# Add scripts directory to path
sys.path.append(str(Path(__file__).parent.parent / 'scripts'))


app = FastAPI(
    title="AI Social Media Analytics API",
    description="AI-powered social media data collection and analysis",
    version="1.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_path = Path(__file__).parent.parent / "static"
static_path.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

# Mount templates
templates_path = Path(__file__).parent.parent / "templates"


@app.get("/")
async def root():
    """Serve the main dashboard HTML"""
    index_path = templates_path / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "AI Social Media Analytics Dashboard API", "status": "running"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    }


@app.get("/api/analysis/latest")
async def get_latest_analysis():
    """Get the most recent analysis results"""
    try:
        analysis_dir = Path("data/analysis")

        if not analysis_dir.exists():
            raise HTTPException(
                status_code=404, detail="No analysis data found")

        # Find latest JSON file
        json_files = list(analysis_dir.glob("analysis_results_*.json"))

        if not json_files:
            raise HTTPException(
                status_code=404, detail="No analysis results found")

        latest_file = max(json_files, key=lambda p: p.stat().st_mtime)

        with open(latest_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return {
            "status": "success",
            "timestamp": datetime.fromtimestamp(latest_file.stat().st_mtime).isoformat(),
            "data": data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/data/analyzed")
async def get_analyzed_data():
    """Get the analyzed dataset with all ML features"""
    try:
        analysis_dir = Path("data/analysis")

        if not analysis_dir.exists():
            raise HTTPException(
                status_code=404, detail="No analysis data found")

        # Find latest CSV file
        csv_files = list(analysis_dir.glob("analyzed_data_*.csv"))

        if not csv_files:
            raise HTTPException(
                status_code=404, detail="No analyzed data found")

        latest_file = max(csv_files, key=lambda p: p.stat().st_mtime)

        # Read CSV
        df = pd.read_csv(latest_file)

        # Convert to JSON-friendly format
        data = df.to_dict('records')

        return {
            "status": "success",
            "count": len(data),
            "columns": df.columns.tolist(),
            "data": data[:100]  # Limit to 100 records for performance
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats/summary")
async def get_summary_stats():
    """Get summary statistics for dashboard widgets"""
    try:
        analysis_dir = Path("data/analysis")

        if not analysis_dir.exists():
            raise HTTPException(
                status_code=404, detail="No analysis data found")

        # Get latest analyzed data
        csv_files = list(analysis_dir.glob("analyzed_data_*.csv"))
        if not csv_files:
            raise HTTPException(
                status_code=404, detail="No analyzed data found")

        latest_file = max(csv_files, key=lambda p: p.stat().st_mtime)
        df = pd.read_csv(latest_file)

        # Calculate summary stats
        summary = {
            "total_posts": len(df),
            "total_engagement": int(df['engagement_total'].sum()),
            "avg_engagement": float(df['engagement_total'].mean()),
            "sentiment_distribution": df['sentiment'].value_counts().to_dict(),
            "top_topics": df['dominant_topic'].value_counts().head(5).to_dict(),
            "languages": df['language'].value_counts().to_dict(),
            "date_range": {
                "start": df['created_at'].min(),
                "end": df['created_at'].max()
            },
            "top_post": {
                "text": df.loc[df['engagement_total'].idxmax(), 'text'][:200],
                "engagement": int(df['engagement_total'].max())
            }
        }

        return {
            "status": "success",
            "data": summary
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/collect/twitter")
async def collect_twitter_data(background_tasks: BackgroundTasks, keyword: str = "AI", limit: int = 100):
    """Trigger Twitter data collection"""

    def fetch_and_analyze():
        try:
            # Fetch data
            fetcher = SocialMediaFetcher()
            raw_data = fetcher.fetch_twitter_data(
                query=keyword, max_results=limit)

            if raw_data and 'error' not in raw_data:
                saved_path = fetcher.save_raw_data(
                    raw_data, platform='twitter')

                if saved_path:
                    # Process data
                    from utility import DataProcessor
                    processed_path = DataProcessor.preprocess_data(saved_path)

                    if processed_path:
                        # Analyze data
                        analyzer = SocialMediaAnalyzer(processed_path)
                        analyzer.run_complete_analysis()

        except Exception as e:
            print(f"Error in background task: {e}")

    # Run in background
    background_tasks.add_task(fetch_and_analyze)

    return {
        "status": "started",
        "message": f"Data collection started for keyword: '{keyword}'",
        "keyword": keyword,
        "limit": limit
    }


@app.post("/api/analyze")
async def run_analysis(background_tasks: BackgroundTasks):
    """Trigger ML analysis on existing processed data"""

    def analyze_data():
        try:
            processed_dir = Path('data/processed')
            csv_files = list(processed_dir.glob('*.csv'))

            if csv_files:
                latest_file = max(csv_files, key=lambda p: p.stat().st_mtime)
                analyzer = SocialMediaAnalyzer(str(latest_file))
                analyzer.run_complete_analysis()

        except Exception as e:
            print(f"Error in analysis: {e}")

    background_tasks.add_task(analyze_data)

    return {
        "status": "started",
        "message": "Analysis started in background"
    }


@app.get("/api/topics")
async def get_topics():
    """Get discovered topics from analysis"""
    try:
        analysis_dir = Path("data/analysis")
        json_files = list(analysis_dir.glob("analysis_results_*.json"))

        if not json_files:
            raise HTTPException(
                status_code=404, detail="No analysis results found")

        latest_file = max(json_files, key=lambda p: p.stat().st_mtime)

        with open(latest_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        topics = data.get('topic_modeling', {}).get('topics', [])

        return {
            "status": "success",
            "count": len(topics),
            "topics": topics
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/keywords")
async def get_keywords():
    """Get top keywords from analysis"""
    try:
        analysis_dir = Path("data/analysis")
        json_files = list(analysis_dir.glob("analysis_results_*.json"))

        if not json_files:
            raise HTTPException(
                status_code=404, detail="No analysis results found")

        latest_file = max(json_files, key=lambda p: p.stat().st_mtime)

        with open(latest_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        keywords = data.get('keyword_extraction', {}).get('keywords', [])

        return {
            "status": "success",
            "count": len(keywords),
            "keywords": keywords
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sentiment/distribution")
async def get_sentiment_distribution():
    """Get sentiment distribution for charts"""
    try:
        analysis_dir = Path("data/analysis")
        json_files = list(analysis_dir.glob("analysis_results_*.json"))

        if not json_files:
            raise HTTPException(
                status_code=404, detail="No analysis results found")

        latest_file = max(json_files, key=lambda p: p.stat().st_mtime)

        with open(latest_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        sentiment_data = data.get('sentiment_analysis', {})

        return {
            "status": "success",
            "distribution": sentiment_data.get('distribution', {}),
            "percentages": sentiment_data.get('percentages', {}),
            "avg_scores": {
                "vader": sentiment_data.get('avg_vader_score', 0),
                "textblob": sentiment_data.get('avg_textblob_score', 0)
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
