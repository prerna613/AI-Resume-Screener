"""
similarity.py
-------------
Module 5 of the AI Resume Intelligence System.

Computes cosine similarity between Sentence-BERT embedding vectors and
ranks resumes against a target job description embedding.

Why cosine similarity?
----------------------
Cosine similarity measures the *angle* between two vectors rather than
their magnitude.  This makes it robust to text length differences — a
short, skill-dense resume and a long, verbose one can score equally well
if they convey the same meaning.  Scores range from 0 (orthogonal /
unrelated) to 1 (identical direction / meaning).

Full pipeline
-------------
resume file
    └─► resume_parser.extract_text()            — raw text
        └─► preprocessing.preprocess_text()     — cleaned tokens
            └─► skill_extractor.extract_skills() — matched skills
                └─► embedding.generate_embedding() — 384-d vector
                    └─► similarity.compute_similarity()  ◄── YOU ARE HERE
                        └─► similarity.rank_resumes()    ◄── YOU ARE HERE

Dependencies
------------
    pip install scikit-learn sentence-transformers numpy
"""

import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Type alias for clarity in signatures
# ---------------------------------------------------------------------------

Embedding  = np.ndarray          # shape: (embedding_dim,)       e.g. (384,)
EmbeddingMatrix = np.ndarray     # shape: (n_resumes, embedding_dim)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_similarity(embedding1: Embedding, embedding2: Embedding) -> float:
    """
    Compute the cosine similarity between two embedding vectors.

    Cosine similarity is defined as:

        similarity = dot(A, B) / (||A|| * ||B||)

    and always lies in [-1, 1].  For Sentence-BERT embeddings (which are
    non-negative after mean-pooling) the practical range is [0, 1].

    Parameters
    ----------
    embedding1 : numpy.ndarray
        First embedding vector, shape ``(embedding_dim,)``.
        Typically a job-description embedding.
    embedding2 : numpy.ndarray
        Second embedding vector, shape ``(embedding_dim,)``.
        Typically a single resume embedding.

    Returns
    -------
    float
        Similarity score in the range ``[0.0, 1.0]``.
        - ``1.0`` → identical semantic meaning
        - ``0.0`` → completely unrelated

    Raises
    ------
    TypeError
        If either argument is not a numpy ndarray.
    ValueError
        If either vector is empty, contains only zeros (no norm), or the
        two vectors have different dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.array([1.0, 0.0, 0.5])
    >>> b = np.array([0.9, 0.1, 0.4])
    >>> compute_similarity(a, b)
    0.9972...
    """
    _validate_embedding(embedding1, label="embedding1")
    _validate_embedding(embedding2, label="embedding2")

    if embedding1.shape != embedding2.shape:
        raise ValueError(
            f"Embedding dimension mismatch: "
            f"embedding1 has shape {embedding1.shape}, "
            f"embedding2 has shape {embedding2.shape}."
        )

    # sklearn expects 2-D arrays: reshape (dim,) → (1, dim)
    vec1 = embedding1.reshape(1, -1)
    vec2 = embedding2.reshape(1, -1)

    score: float = float(cosine_similarity(vec1, vec2)[0][0])

    # Clamp to [0, 1] to absorb any floating-point rounding noise
    score = max(0.0, min(1.0, score))

    logger.debug("Cosine similarity: %.6f", score)
    return score


def rank_resumes(
    job_embedding: Embedding,
    resume_embeddings: list[Embedding],
    top_n: int | None = None,
) -> list[dict]:
    """
    Rank a list of resumes by semantic similarity to a job description.

    Computes the cosine similarity between the job-description embedding
    and every resume embedding, then returns results sorted from most to
    least relevant.

    Parameters
    ----------
    job_embedding : numpy.ndarray
        Embedding vector for the target job description,
        shape ``(embedding_dim,)``.
    resume_embeddings : list[numpy.ndarray]
        List of embedding vectors, one per resume,
        each of shape ``(embedding_dim,)``.
    top_n : int or None, optional
        If provided, return only the top ``top_n`` results.
        Defaults to ``None`` (return all resumes, ranked).

    Returns
    -------
    list[dict]
        List of result dictionaries, sorted by ``similarity`` descending.
        Each dictionary contains:

        .. code-block:: python

            {
                "rank":       int,    # 1-based rank (1 = best match)
                "index":      int,    # original position in resume_embeddings
                "similarity": float,  # cosine similarity score in [0, 1]
            }

    Raises
    ------
    TypeError
        If ``job_embedding`` is not a numpy ndarray, or ``resume_embeddings``
        is not a list.
    ValueError
        If ``resume_embeddings`` is empty, any element has a dimension
        mismatch with ``job_embedding``, or ``top_n`` is not a positive int.

    Examples
    --------
    >>> model    = load_embedding_model()
    >>> job_vec  = generate_embedding("python machine learning", model)
    >>> res_vecs = [generate_embedding(t, model) for t in resume_texts]
    >>> results  = rank_resumes(job_vec, res_vecs, top_n=3)
    >>> results[0]
    {'rank': 1, 'index': 0, 'similarity': 0.89}
    """
    # --- Input validation ---
    _validate_embedding(job_embedding, label="job_embedding")

    if not isinstance(resume_embeddings, list):
        raise TypeError(
            f"'resume_embeddings' must be a list, "
            f"got {type(resume_embeddings).__name__!r}."
        )
    if not resume_embeddings:
        raise ValueError("'resume_embeddings' is empty — no resumes to rank.")

    if top_n is not None:
        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError(f"'top_n' must be a positive integer, got {top_n!r}.")
        top_n = min(top_n, len(resume_embeddings))

    # Stack all resume vectors into a matrix for a single vectorised call:
    # shape → (n_resumes, embedding_dim)
    try:
        resume_matrix: EmbeddingMatrix = np.vstack(resume_embeddings)
    except ValueError as exc:
        raise ValueError(
            "Could not stack resume embeddings — ensure all vectors have "
            "the same dimension."
        ) from exc

    job_vec = job_embedding.reshape(1, -1)            # (1, dim)

    # cosine_similarity returns shape (1, n_resumes); flatten to 1-D
    scores: np.ndarray = cosine_similarity(job_vec, resume_matrix)[0]

    # Clamp each score to [0, 1] for safety
    scores = np.clip(scores, 0.0, 1.0)

    # Build result list with original indices, then sort highest → lowest
    ranked: list[dict] = sorted(
        [
            {"rank": 0, "index": i, "similarity": round(float(scores[i]), 4)}
            for i in range(len(resume_embeddings))
        ],
        key=lambda r: r["similarity"],
        reverse=True,
    )

    # Assign 1-based ranks after sorting
    for position, result in enumerate(ranked, start=1):
        result["rank"] = position

    if top_n is not None:
        ranked = ranked[:top_n]

    logger.info(
        "Ranked %d resume(s). Top score: %.4f (index %d).",
        len(ranked),
        ranked[0]["similarity"],
        ranked[0]["index"],
    )
    return ranked


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _validate_embedding(embedding: np.ndarray, label: str = "embedding") -> None:
    """
    Raise TypeError or ValueError for invalid embedding inputs.

    Parameters
    ----------
    embedding : numpy.ndarray
        The vector to validate.
    label : str
        Variable name used in error messages for clarity.
    """
    if not isinstance(embedding, np.ndarray):
        raise TypeError(
            f"'{label}' must be a numpy.ndarray, "
            f"got {type(embedding).__name__!r}."
        )
    if embedding.size == 0:
        raise ValueError(f"'{label}' is an empty array.")
    if np.linalg.norm(embedding) == 0:
        raise ValueError(
            f"'{label}' is a zero vector — cosine similarity is undefined."
        )


# ---------------------------------------------------------------------------
# Demo — full pipeline showcase
# Run:  python similarity.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    # Import upstream pipeline modules
    # (adjust import paths if running from inside backend/modules/)
    try:
        from modules.Embedding import load_embedding_model, generate_embedding, generate_embeddings_batch
    except ModuleNotFoundError:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from modules.Embedding import load_embedding_model, generate_embedding, generate_embeddings_batch

    print("=" * 62)
    print("  AI RESUME INTELLIGENCE SYSTEM — Similarity Module Demo")
    print("=" * 62)

    # ── Step 1: Load model ───────────────────────────────────────────────
    print("\n[STEP 1]  Loading Sentence-BERT model …\n")
    model = load_embedding_model()

    # ── Step 2: Define inputs ────────────────────────────────────────────
    job_text = "python machine learning tensorflow"

    resume_texts = [
        "python machine learning",           # high overlap
        "java backend developer",            # low overlap
        "deep learning tensorflow python",   # high overlap
        "sql database administrator oracle", # no overlap
        "aws cloud devops docker kubernetes", # moderate overlap
    ]

    print(f"[STEP 2]  Job Description:\n  '{job_text}'\n")
    print(f"[STEP 3]  Resumes to rank: {len(resume_texts)}\n")
    for i, t in enumerate(resume_texts, 1):
        print(f"  Resume {i}: '{t}'")

    # ── Step 3: Generate embeddings ──────────────────────────────────────
    print("\n[STEP 4]  Generating embeddings …\n")
    job_embedding     = generate_embedding(job_text, model)
    resume_embeddings = [generate_embedding(t, model) for t in resume_texts]

    # ── Step 4: Pairwise similarity (compute_similarity) ─────────────────
    print("[STEP 5]  Pairwise cosine similarity scores:\n")
    for i, (text, r_emb) in enumerate(zip(resume_texts, resume_embeddings), 1):
        score = compute_similarity(job_embedding, r_emb)
        bar   = "█" * int(score * 40)
        print(f"  Resume {i} similarity: {score:.4f}  {bar}")
        print(f"           '{text}'\n")

    # ── Step 5: Ranked results (rank_resumes) ─────────────────────────────
    print("[STEP 6]  Ranked resume results:\n")
    ranked = rank_resumes(job_embedding, resume_embeddings)

    header = f"  {'Rank':<6}{'Index':<8}{'Score':<10}  Resume Text"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for result in ranked:
        rank  = result["rank"]
        idx   = result["index"]
        score = result["similarity"]
        text  = resume_texts[idx]
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, "  ")
        print(f"  {rank:<6}{idx + 1:<8}{score:<10.4f}  {medal} '{text}'")

    # ── Step 6: Top-N filter ──────────────────────────────────────────────
    print("\n[STEP 7]  Top-3 matches only:\n")
    top3 = rank_resumes(job_embedding, resume_embeddings, top_n=3)
    for result in top3:
        print(
            f"  Rank {result['rank']} | Resume {result['index'] + 1} "
            f"| Score: {result['similarity']:.4f} "
            f"| '{resume_texts[result['index']]}'"
        )

    print("\n" + "=" * 62)
    print("  Pipeline complete — similarity scores ready for reporting.")
    print("=" * 62)