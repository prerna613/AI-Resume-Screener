"""
embedding.py
------------
Module 4 of the AI Resume Intelligence System.

Generates dense semantic embedding vectors from cleaned resume or
job-description text using Sentence-BERT (via the sentence-transformers
library).  Embeddings capture *meaning*, not just keyword overlap, making
them the foundation for cosine-similarity matching in the next pipeline
stage.

Model
-----
    all-MiniLM-L6-v2
        - Output dimension : 384
        - Speed            : ~14 200 sentences/sec on CPU
        - Quality          : strong semantic similarity benchmark scores
        - Size             : ~80 MB (downloaded once, cached by HuggingFace)

Full pipeline
-------------
resume file
    └─► resume_parser.extract_text()          — raw text
        └─► preprocessing.preprocess_text()   — cleaned token string
            └─► skill_extractor.extract_skills() — matched skills list
                └─► embedding.generate_embedding()  — 384-d vector
                    └─► similarity scoring           — ranked matches

Dependencies
------------
    pip install sentence-transformers
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Module logger — integrates cleanly with any root logging configuration
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME: str = "all-MiniLM-L6-v2"

# Module-level singleton — populated by load_embedding_model() and reused
# across all subsequent calls, so the model is never loaded more than once
# per interpreter session.
_model_instance: SentenceTransformer | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """
    Load the Sentence-BERT model and cache it as a module-level singleton.

    On the first call the model weights are downloaded from HuggingFace Hub
    (~80 MB) and stored in the local HuggingFace cache directory.  Every
    subsequent call — within the same process — returns the already-loaded
    instance instantly, avoiding redundant I/O and memory allocation.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.
        Defaults to ``"all-MiniLM-L6-v2"``.

    Returns
    -------
    SentenceTransformer
        A ready-to-use embedding model instance.

    Raises
    ------
    OSError
        If the model cannot be downloaded (e.g. no internet connection and
        the model is not already cached locally).

    Examples
    --------
    >>> model = load_embedding_model()
    >>> type(model)
    <class 'sentence_transformers.SentenceTransformer'>
    """
    global _model_instance

    if _model_instance is None:
        logger.info("Loading Sentence-BERT model: '%s' …", model_name)
        _model_instance = SentenceTransformer(model_name)
        logger.info(
            "Model loaded. Embedding dimension: %d",
            _model_instance.get_sentence_embedding_dimension(),
        )
    else:
        logger.debug("Returning cached model instance ('%s').", model_name)

    return _model_instance


def generate_embedding(text: str, model: SentenceTransformer) -> np.ndarray:
    """
    Generate a single semantic embedding vector for the given text.

    The vector encodes the *meaning* of the text in a 384-dimensional
    space (for ``all-MiniLM-L6-v2``).  Cosine similarity between two such
    vectors measures semantic relatedness — the next pipeline stage uses
    this to rank resume–job-description pairs.

    Parameters
    ----------
    text : str
        Cleaned resume or job-description text produced by
        ``preprocessing.preprocess_text()``.
    model : SentenceTransformer
        Model instance returned by ``load_embedding_model()``.

    Returns
    -------
    numpy.ndarray
        1-D float32 array of shape ``(embedding_dim,)`` — e.g. ``(384,)``
        for ``all-MiniLM-L6-v2``.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    ValueError
        If ``text`` is empty or contains only whitespace.

    Examples
    --------
    >>> model = load_embedding_model()
    >>> vec = generate_embedding("python machine learning docker", model)
    >>> vec.shape
    (384,)
    """
    _validate_text(text, label="text")

    # convert_to_numpy=True returns a plain ndarray (no torch dependency needed
    # downstream); show_progress_bar=False keeps single-item calls silent.
    embedding: np.ndarray = model.encode(
        text,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    logger.debug("Generated embedding with shape %s.", embedding.shape)
    return embedding


def generate_embeddings_batch(
    text_list: list[str],
    model: SentenceTransformer,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Generate semantic embeddings for a list of texts in one batched call.

    Processing texts in batch is significantly faster than calling
    ``generate_embedding`` in a loop because the model can parallelise
    the forward pass across the entire batch.

    Parameters
    ----------
    text_list : list[str]
        Non-empty list of cleaned text strings (resumes or job descriptions).
    model : SentenceTransformer
        Model instance returned by ``load_embedding_model()``.
    batch_size : int
        Number of texts processed per forward pass.  Increase for GPUs;
        keep low (16–32) on memory-constrained CPUs.  Defaults to ``32``.

    Returns
    -------
    numpy.ndarray
        2-D float32 array of shape ``(n_texts, embedding_dim)`` — e.g.
        ``(50, 384)`` for 50 resumes with ``all-MiniLM-L6-v2``.
        Row ``i`` is the embedding for ``text_list[i]``.

    Raises
    ------
    TypeError
        If ``text_list`` is not a list.
    ValueError
        If ``text_list`` is empty, or any element is not a non-empty string.

    Examples
    --------
    >>> model  = load_embedding_model()
    >>> texts  = ["python developer", "data scientist sql tensorflow"]
    >>> matrix = generate_embeddings_batch(texts, model)
    >>> matrix.shape
    (2, 384)
    """
    if not isinstance(text_list, list):
        raise TypeError(
            f"'text_list' must be a list, got {type(text_list).__name__!r}."
        )
    if not text_list:
        raise ValueError("'text_list' is empty — nothing to embed.")

    for idx, item in enumerate(text_list):
        _validate_text(item, label=f"text_list[{idx}]")

    logger.info(
        "Generating embeddings for %d text(s) (batch_size=%d) …",
        len(text_list),
        batch_size,
    )

    embeddings: np.ndarray = model.encode(
        text_list,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=len(text_list) > 10,  # only show bar for larger batches
    )
    logger.info("Batch embedding complete. Matrix shape: %s.", embeddings.shape)
    return embeddings


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _validate_text(text: str, label: str = "text") -> None:
    """Raise TypeError / ValueError for invalid text inputs."""
    if not isinstance(text, str):
        raise TypeError(f"'{label}' must be a str, got {type(text).__name__!r}.")
    if not text.strip():
        raise ValueError(f"'{label}' is empty or contains only whitespace.")


# ---------------------------------------------------------------------------
# Demo — end-to-end embedding pipeline showcase
# Run:  python embedding.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 62)
    print("  AI RESUME INTELLIGENCE SYSTEM — Embedding Module Demo")
    print("=" * 62)

    # ── Step 1: Load model (singleton — safe to call multiple times) ─────
    print("\n[STEP 1]  Loading Sentence-BERT model …\n")
    model = load_embedding_model()
    dim   = model.get_sentence_embedding_dimension()
    print(f"  Model     : {MODEL_NAME}")
    print(f"  Embedding dimension: {dim}")

    # ── Step 2: Single embedding ─────────────────────────────────────────
    sample_text = "python machine learning tensorflow docker"
    print(f"\n[STEP 2]  Single embedding\n  Input : '{sample_text}'")
    vector = generate_embedding(sample_text, model)
    print(f"  Embedding dimension : {len(vector)}")
    print(f"  Vector dtype        : {vector.dtype}")
    print(f"  First 5 values      : {vector[:5].round(6)}")

    # ── Step 3: Batch embeddings ─────────────────────────────────────────
    resume_texts = [
        "python machine learning tensorflow docker aws",
        "java spring boot microservices kubernetes sql",
        "react javascript typescript node js rest api",
        "data science deep learning pytorch nlp sql",
    ]
    print(f"\n[STEP 3]  Batch embeddings ({len(resume_texts)} texts)")
    matrix = generate_embeddings_batch(resume_texts, model)
    print(f"  Output matrix shape : {matrix.shape}   (n_texts × embedding_dim)")

    # ── Step 4: Cosine similarity preview (teaser for Module 5) ─────────
    print("\n[STEP 4]  Cosine similarity preview (resume vs job description)")

    job_desc_text = "looking for python developer experienced machine learning aws"
    job_vec       = generate_embedding(job_desc_text, model)

    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print(f"\n  Job description: '{job_desc_text}'\n")
    for i, (resume, resume_vec) in enumerate(zip(resume_texts, matrix), start=1):
        score = _cosine(resume_vec, job_vec)
        bar   = "█" * int(score * 30)
        print(f"  Resume {i}: {score:.4f}  {bar}")
        print(f"           '{resume}'")

    print("\n" + "=" * 62)
    print("  Pipeline stage complete — vectors ready for similarity scoring.")
    print("=" * 62)