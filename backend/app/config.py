import os
from pathlib import Path
from dotenv import load_dotenv

# Load backend/.env if present
BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
load_dotenv(BASE_DIR / ".env")

# News / Search API Settings
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()
NEWS_API_URL = os.getenv("NEWS_API_URL", "https://newsapi.org/v2/everything").strip()
API_TIMEOUT_SECONDS = int(os.getenv("API_TIMEOUT_SECONDS", "8"))
MAX_CANDIDATE_ARTICLES = int(os.getenv("MAX_CANDIDATE_ARTICLES", "15"))
TOP_K_EVIDENCE = int(os.getenv("TOP_K_EVIDENCE", "5"))

# Embedding & Filtering Thresholds
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
MIN_RELEVANCE_THRESHOLD = float(os.getenv("MIN_RELEVANCE_THRESHOLD", "0.32"))
REDUNDANCY_THRESHOLD = float(os.getenv("REDUNDANCY_THRESHOLD", "0.85"))

# Local Mock Cache Settings (for offline/demo/rate-limit safety)
USE_MOCK_CACHE = os.getenv("USE_MOCK_CACHE", "false").lower() == "true"
MOCK_CACHE_PATH = Path(
    os.getenv("MOCK_CACHE_PATH", str(REPO_ROOT / "data" / "mock_retrieval.json"))
)

# Publisher Reliability Weights (0.0 to 1.0)
TRUSTED_DOMAINS = {
    "reuters.com": 1.0,
    "apnews.com": 1.0,
    "bbc.com": 0.95,
    "bbc.co.uk": 0.95,
    "thehindu.com": 0.95,
    "indianexpress.com": 0.90,
    "ndtv.com": 0.85,
    "timesofindia.indiatimes.com": 0.80,
    "aljazeera.com": 0.85,
    "npr.org": 0.90,
}
DEFAULT_RELIABILITY_SCORE = 0.50