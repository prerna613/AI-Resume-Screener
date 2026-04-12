"""
sbert_model.py
--------------
Centralised Sentence-BERT model registry for the AI Resume Intelligence System.

Loads the ``all-MiniLM-L6-v2`` model exactly once per interpreter session
and exposes it to every backend module through a shared singleton.  This
prevents redundant disk I/O and memory allocation when multiple modules
(embedding.py, similarity.py, etc.) need the model simultaneously.

Architecture note
-----------------
All other backend modules should obtain the model through this file:

    from backend.models.sbert_model import load_sbert_model
    model = load_sbert_model()   # instant after first call

Dependencies
------------
    pip install sentence-transformers
"""

import logging
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME: str = "all-MiniLM-L6-v2"
"""HuggingFace model identifier for Sentence-BERT."""

# ---------------------------------------------------------------------------
# Singleton state — private, never accessed directly by other modules
# ---------------------------------------------------------------------------

_sbert_instance: SentenceTransformer | None = None
"""
Module-level model cache.  ``None`` until the first call to
``load_sbert_model()``.  After that, every call returns this same object.
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_sbert_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """
    Load the Sentence-BERT model and cache it as a module-level singleton.

    On the **first call**, the model weights are downloaded from HuggingFace
    Hub (~80 MB) and stored in the local HuggingFace cache directory
    (``~/.cache/huggingface/``).  Every **subsequent call** within the same
    process returns the already-loaded instance immediately, with no disk I/O
    or memory overhead.

    This singleton design means that regardless of how many backend modules
    call ``load_sbert_model()``, the underlying ``SentenceTransformer``
    object is constructed only once.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier to load.
        Defaults to ``"all-MiniLM-L6-v2"``.

    Returns
    -------
    SentenceTransformer
        A ready-to-use Sentence-BERT model instance.

    Raises
    ------
    OSError
        If the model cannot be downloaded (e.g. no internet connection)
        and is not already present in the local HuggingFace cache.

    Examples
    --------
    >>> model = load_sbert_model()
    Loading Sentence-BERT model: 'all-MiniLM-L6-v2' ...
    Model loaded successfully.
    >>> type(model)
    <class 'sentence_transformers.SentenceTransformer'>
    """
    global _sbert_instance

    if _sbert_instance is None:
        logger.info("Loading Sentence-BERT model: '%s' ...", model_name)
        print(f"Loading Sentence-BERT model...")

        _sbert_instance = SentenceTransformer(model_name)

        dim = _sbert_instance.get_sentence_embedding_dimension()
        logger.info(
            "Model loaded successfully. Embedding dimension: %d.", dim
        )
        print(f"Model loaded successfully.")
    else:
        logger.debug(
            "Returning cached Sentence-BERT instance ('%s').", model_name
        )

    return _sbert_instance


def get_embedding_dimension() -> int:
    """
    Return the embedding output dimension of the loaded Sentence-BERT model.

    Calls ``load_sbert_model()`` internally, so it is safe to call this
    function before explicitly loading the model — the singleton is
    initialised on demand.

    For ``all-MiniLM-L6-v2`` the dimension is always **384**.

    Returns
    -------
    int
        Number of dimensions in each embedding vector (e.g. ``384``).

    Examples
    --------
    >>> dim = get_embedding_dimension()
    >>> print(dim)
    384
    """
    model = load_sbert_model()
    return model.get_sentence_embedding_dimension()


# ---------------------------------------------------------------------------
# Demo — standalone run
# Run:  python sbert_model.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 50)
    print("  AI Resume Intelligence — SBERT Model Demo")
    print("=" * 50)

    # ── Load model (first call — triggers download/cache load) ───────────
    model = load_sbert_model()

    # ── Embedding dimension ───────────────────────────────────────────────
    dim = get_embedding_dimension()
    print(f"Embedding dimension: {dim}")

    # ── Verify singleton: second call must not reload ─────────────────────
    print("\nCalling load_sbert_model() a second time ...")
    model_2 = load_sbert_model()
    print(f"Same instance returned: {model is model_2}")

    print("=" * 50)