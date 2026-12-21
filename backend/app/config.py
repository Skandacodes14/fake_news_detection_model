import os
from pathlib import Path
from dotenv import load_dotenv

# Load backend/.env if present
BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
load_dotenv(BASE_DIR / ".env")

# News / Search API Settings
SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "serper").strip().lower()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()
SERPER_API_URL = os.getenv(
    "SERPER_API_URL", "https://google.serper.dev/search"
).strip()
SERPER_NEWS_URL = os.getenv(
    "SERPER_NEWS_URL", "https://google.serper.dev/news"
).strip()
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()
NEWS_API_URL = os.getenv("NEWS_API_URL", "https://newsapi.org/v2/everything").strip()
API_TIMEOUT_SECONDS = int(os.getenv("API_TIMEOUT_SECONDS", "10"))
NEWSAPI_RETRY_ATTEMPTS = int(os.getenv("NEWSAPI_RETRY_ATTEMPTS", "2"))
NEWSAPI_RETRY_BACKOFF_SECONDS = float(
    os.getenv("NEWSAPI_RETRY_BACKOFF_SECONDS", "0.5")
)
MAX_CANDIDATE_ARTICLES = int(os.getenv("MAX_CANDIDATE_ARTICLES", "30"))
TOP_K_EVIDENCE = int(os.getenv("TOP_K_EVIDENCE", "10"))

# Embedding & Filtering Thresholds
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
).strip()
MIN_RELEVANCE_THRESHOLD = float(os.getenv("MIN_RELEVANCE_THRESHOLD", "0.48"))
REDUNDANCY_THRESHOLD = float(os.getenv("REDUNDANCY_THRESHOLD", "0.85"))

# Full-Text Passage Enrichment Settings
ENABLE_FULL_TEXT_ENRICHMENT = (
    os.getenv("ENABLE_FULL_TEXT_ENRICHMENT", "true").lower() == "true"
)
ARTICLE_FETCH_TIMEOUT_SECONDS = float(
    os.getenv("ARTICLE_FETCH_TIMEOUT_SECONDS", "4.0")
)
MAX_ARTICLE_BYTES = int(os.getenv("MAX_ARTICLE_BYTES", "524288"))
TOP_PASSAGES_PER_ARTICLE = int(os.getenv("TOP_PASSAGES_PER_ARTICLE", "3"))
MAX_PREMISE_CHARS = int(os.getenv("MAX_PREMISE_CHARS", "1200"))

# NLI & Verdict Calibration Thresholds
NLI_CONTRADICTION_THRESHOLD = float(
    os.getenv("NLI_CONTRADICTION_THRESHOLD", "0.82")
)
NLI_SNIPPET_CONTRADICTION_THRESHOLD = float(
    os.getenv("NLI_SNIPPET_CONTRADICTION_THRESHOLD", "0.90")
)
NLI_CONTRADICTION_MARGIN = float(
    os.getenv("NLI_CONTRADICTION_MARGIN", "0.25")
)
MIN_DIRECTIONAL_SIMILARITY = float(
    os.getenv("MIN_DIRECTIONAL_SIMILARITY", "0.50")
)

# Local Mock Cache Settings (for offline/demo/rate-limit safety)
USE_MOCK_CACHE = os.getenv("USE_MOCK_CACHE", "false").lower() == "true"
MOCK_CACHE_PATH = Path(
    os.getenv("MOCK_CACHE_PATH", str(REPO_ROOT / "data" / "mock_retrieval.json"))
)

# Publisher Reliability Weights (0.0 to 1.0)
TRUSTED_DOMAINS = {
    # Wire services & global broadcasters
    "reuters.com": 1.0,
    "apnews.com": 1.0,
    "bbc.com": 0.95,
    "bbc.co.uk": 0.95,
    "npr.org": 0.90,
    "aljazeera.com": 0.85,
    "dw.com": 0.90,
    "france24.com": 0.88,
    # Major international & US outlets
    "theguardian.com": 0.90,
    "nytimes.com": 0.90,
    "washingtonpost.com": 0.90,
    "bloomberg.com": 0.90,
    "cnbc.com": 0.88,
    "cbsnews.com": 0.88,
    "nbcnews.com": 0.88,
    "abcnews.go.com": 0.88,
    "cnn.com": 0.82,
    "forbes.com": 0.82,
    # Indian news outlets
    "thehindu.com": 0.95,
    "indianexpress.com": 0.90,
    "ndtv.com": 0.85,
    "indiatoday.in": 0.85,
    "hindustantimes.com": 0.85,
    "livemint.com": 0.85,
    "business-standard.com": 0.85,
    "economictimes.com": 0.85,
    "economictimes.indiatimes.com": 0.85,
    "timesofindia.indiatimes.com": 0.80,
    "deccanherald.com": 0.85,
    "aninews.in": 0.80,
    "newsonair.gov.in": 0.90,
    # Science, tech, sports & fact-checking
    "nature.com": 0.98,
    "science.org": 0.98,
    "sciencedaily.com": 0.90,
    "space.com": 0.88,
    "techcrunch.com": 0.85,
    "theverge.com": 0.82,
    "arstechnica.com": 0.88,
    "espncricinfo.com": 0.90,
    "espn.com": 0.88,
    "snopes.com": 0.95,
    "politifact.com": 0.95,
    "factcheck.org": 0.95,
    # Official government / international organizations / encyclopedias
    "nasa.gov": 0.98,
    "who.int": 0.98,
    "un.org": 0.98,
    "unfccc.int": 0.98,
    "nih.gov": 0.98,
    "cdc.gov": 0.98,
    "pmc.ncbi.nlm.nih.gov": 0.95,
    "nobelprize.org": 0.98,
    "isro.gov.in": 0.98,
    "pib.gov.in": 0.95,
    "icc-cricket.com": 0.92,
    "fide.com": 0.92,
    "wikipedia.org": 0.85,
}
DEFAULT_RELIABILITY_SCORE = 0.50

# Video, social media, and unwanted domains excluded from search & normalization
BLOCKED_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "fb.com",
    "fb.watch",
    "channel4.com",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "reddit.com",
    "pinterest.com",
)
TRUSTED_SOURCES_ONLY = os.getenv("TRUSTED_SOURCES_ONLY", "true").lower() == "true"

# Domains used for a final official-source retrieval fallback.
OFFICIAL_DOMAINS = (
    "who.int",
    "nasa.gov",
    "cdc.gov",
    "nih.gov",
    "un.org",
    "isro.gov.in",
    "pib.gov.in",
    "gov.in",
    "gov.uk",
)
