import json
import random

import pytest

POSITIVE = ["I love this new AI tool, it is amazing and helpful",
            "Great results with machine learning today, very happy",
            "Fantastic progress in AI research, wonderful work"]
NEGATIVE = ["This AI update is terrible and broken, I hate it",
            "Awful experience with the chatbot, very disappointing",
            "Worst model release ever, so bad and frustrating"]
NEUTRAL = ["The AI conference starts on Monday in the main hall",
           "A new machine learning paper was published this week",
           "The model has seven billion parameters and two layers"]


@pytest.fixture
def raw_twitter_file(tmp_path):
    """A small synthetic Twitter API v2 response (no real users)."""
    rng = random.Random(0)
    tweets, users = [], []
    for i in range(45):
        text = rng.choice(POSITIVE + NEGATIVE + NEUTRAL) + f" #AI @user{i % 5} https://t.co/x{i}"
        tweets.append({
            "id": str(1000 + i), "author_id": str(i % 5), "lang": "en",
            "created_at": f"2025-11-30T0{i % 10}:00:00.000Z", "text": text,
            "public_metrics": {"retweet_count": rng.randint(0, 50), "reply_count": rng.randint(0, 10),
                               "like_count": rng.randint(0, 200), "quote_count": rng.randint(0, 5)},
        })
    for u in range(5):
        users.append({"id": str(u), "username": f"user{u}", "name": f"User {u}", "verified": False})
    path = tmp_path / "twitter_raw_test.json"
    path.write_text(json.dumps({"data": tweets, "includes": {"users": users}}), encoding="utf-8")
    return path
