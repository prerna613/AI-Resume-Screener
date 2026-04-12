"""
preprocessing.py
----------------
Module 2 of the AI Resume Intelligence System.

Preprocesses raw resume text extracted by resume_parser.py into
a clean, normalised token string ready for downstream NLP tasks
(TF-IDF vectorisation, embedding, keyword extraction, etc.).

Pipeline
--------
raw text
    └─► lowercase
        └─► word tokenisation   (NLTK punkt)
            └─► punctuation removal
                └─► stopword removal  (NLTK English corpus)
                    └─► cleaned text  (single space-joined string)

Dependencies
------------
    pip install nltk

NLTK data (downloaded automatically on first run):
    - punkt_tab   — tokeniser models
    - stopwords   — English stopword list
"""

import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords


# ---------------------------------------------------------------------------
# One-time NLTK resource bootstrap
# ---------------------------------------------------------------------------

def _ensure_nltk_resources() -> None:
    """
    Download required NLTK corpora if they are not already present.
    Called once at module import time — subsequent imports are instant
    because NLTK caches the data on disk.
    """
    resources = {
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords":    "stopwords",
    }
    for path, package in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


_ensure_nltk_resources()


# ---------------------------------------------------------------------------
# Module-level constant — build once, reuse on every call
# ---------------------------------------------------------------------------

_STOP_WORDS: frozenset = frozenset(stopwords.words("english"))
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


# ---------------------------------------------------------------------------
# Private step functions
# ---------------------------------------------------------------------------

def _to_lowercase(text: str) -> str:
    """Convert all characters to lowercase for case-insensitive comparison."""
    return text.lower()


def _tokenize(text: str) -> list[str]:
    """
    Split text into individual word tokens using NLTK's Punkt tokeniser.

    Punkt is language-aware and handles abbreviations, hyphenated words,
    and sentence boundaries better than a naive str.split().
    """
    return word_tokenize(text)


def _remove_punctuation(tokens: list[str]) -> list[str]:
    """
    Strip punctuation characters from every token and discard empty results.

    Uses a translation table built from string.punctuation for efficiency.
    Example: "bachelor's" → "bachelors", "c++" → "c", "." → (dropped)
    """
    cleaned = [token.translate(_PUNCTUATION_TABLE) for token in tokens]
    return [token for token in cleaned if token]  # drop empty strings


def _remove_stopwords(tokens: list[str]) -> list[str]:
    """
    Remove common English stopwords (e.g. 'the', 'and', 'is', 'in').

    Stopwords carry little semantic meaning for resume analysis and
    inflate feature vectors without adding signal.
    """
    return [token for token in tokens if token not in _STOP_WORDS]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    """
    Preprocess raw resume text for NLP processing.

    Applies a sequential cleaning pipeline:
        1. Lowercase conversion
        2. Word tokenisation
        3. Punctuation removal
        4. English stopword removal

    Parameters
    ----------
    text : str
        Raw text as returned by ``resume_parser.extract_text()``.

    Returns
    -------
    str
        A single whitespace-separated string of meaningful tokens,
        suitable for vectorisation, keyword extraction, or further NLP.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    ValueError
        If ``text`` is empty or contains only whitespace.

    Examples
    --------
    >>> preprocess_text("Experienced Python Developer with 5 years of experience.")
    'experienced python developer 5 years experience'
    """
    # --- Input validation ---
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__!r}.")
    if not text.strip():
        raise ValueError("Input text is empty or contains only whitespace.")

    # --- Pipeline ---
    text   = _to_lowercase(text)          # Step 1: lowercase
    tokens = _tokenize(text)              # Step 2: tokenise
    tokens = _remove_punctuation(tokens)  # Step 3: remove punctuation
    tokens = _remove_stopwords(tokens)    # Step 4: remove stopwords

    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Example usage — demonstrates integration with resume_parser.py
# ---------------------------------------------------------------------------
#
#   Resume text  ──►  preprocess_text()  ──►  cleaned text
#
# Run directly:  python preprocessing.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Simulated raw text as produced by resume_parser.extract_text()
    SAMPLE_RESUME_TEXT = """
    John Doe | john.doe@email.com | LinkedIn: linkedin.com/in/johndoe

    SUMMARY
    Experienced Software Engineer with 7+ years of experience in Python,
    machine learning, and cloud infrastructure. Adept at building scalable
    systems and leading cross-functional teams.

    SKILLS
    Python, Java, C++, SQL, TensorFlow, PyTorch, AWS, Docker, Kubernetes

    EXPERIENCE
    Senior Software Engineer — TechCorp Inc.  (2019 – Present)
    - Designed and deployed ML pipelines processing 10M+ records daily.
    - Reduced model inference latency by 40% through optimisation.

    EDUCATION
    B.Sc. Computer Science — State University, 2016
    """

    # ── Step 1: (in production, replace this with resume_parser output) ──
    # from resume_parser import extract_text
    # raw_text = extract_text("data/resumes/john_doe.pdf")
    raw_text = SAMPLE_RESUME_TEXT          # using sample text here

    # ── Step 2: Preprocess ───────────────────────────────────────────────
    cleaned = preprocess_text(raw_text)

    # ── Step 3: Inspect results ──────────────────────────────────────────
    print("=" * 60)
    print("AI RESUME INTELLIGENCE SYSTEM — Preprocessing Demo")
    print("=" * 60)

    print("\n[RAW TEXT]\n")
    print(raw_text.strip())

    print("\n[CLEANED TEXT]\n")
    print(cleaned)

    print("\n[STATS]")
    raw_words     = raw_text.split()
    cleaned_words = cleaned.split()
    print(f"  Raw token count    : {len(raw_words)}")
    print(f"  Cleaned token count: {len(cleaned_words)}")
    print(f"  Tokens removed     : {len(raw_words) - len(cleaned_words)}")
    print("=" * 60)