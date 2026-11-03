import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.utility import DataProcessor


@pytest.mark.parametrize("raw,expected", [
    ("Check this https://t.co/abc out", "Check this out"),
    ("hello @someone how are you", "hello how are you"),
    ("#AI is <b>great</b>!", "AI is great!"),
    ("emoji 🚀🔥 test", "emoji test"),
    (None, ""),
])
def test_clean_text(raw, expected):
    assert DataProcessor.clean_text(raw) == expected


def test_parse_twitter_data_engagement_and_users(raw_twitter_file):
    raw = json.loads(raw_twitter_file.read_text(encoding="utf-8"))
    rows = DataProcessor.parse_twitter_data(raw)
    assert len(rows) == 45
    first = rows[0]
    m = raw["data"][0]["public_metrics"]
    assert first["engagement_total"] == sum(m.values())
    assert first["author_username"] == "user0"
    assert "https://" not in first["text_cleaned"]


def test_full_pipeline(raw_twitter_file, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # analysis writes to ./data/analysis
    processed = DataProcessor.preprocess_data(raw_twitter_file, tmp_path / "processed.csv")
    assert processed and Path(processed).exists()
    assert len(pd.read_csv(processed)) == 45

    from scripts.nlp_analysis import SocialMediaAnalyzer
    results = SocialMediaAnalyzer(str(processed)).run_complete_analysis()

    sentiment = results["sentiment_analysis"]["distribution"]
    assert set(sentiment) <= {"positive", "neutral", "negative"}
    assert sum(sentiment.values()) == 45
    assert sentiment.get("positive", 0) > 0 and sentiment.get("negative", 0) > 0
    assert results["topic_modeling"]["n_topics"] == 5
    assert results["insights"]
    assert list(Path("data/analysis").glob("analysis_results_*.json"))
