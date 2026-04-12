"""
ranking.py
----------
Module 6 of the AI Resume Intelligence System.

Combines resume identifiers with their cosine similarity scores,
sorts candidates from best to worst match, and returns a clean
ranked list ready for API responses, report generation, or UI display.

Full pipeline
-------------
resume file
    └─► resume_parser.extract_text()             — raw text
        └─► preprocessing.preprocess_text()      — cleaned tokens
            └─► skill_extractor.extract_skills()  — matched skills
                └─► embedding.generate_embedding() — 384-d vector
                    └─► similarity.rank_resumes()  — similarity scores
                        └─► ranking.rank_candidates() ◄── YOU ARE HERE

Dependencies
------------
    None — standard library only.
"""

import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def rank_candidates(
    resume_names: list[str],
    similarity_scores: list[float],
    top_n: int | None = None,
) -> list[dict]:
    """
    Rank candidates by combining resume names with their similarity scores.

    Takes parallel lists of resume identifiers and their corresponding
    cosine similarity scores (produced by ``similarity.py``), sorts
    them highest-score-first, and returns a structured ranking list
    with 1-based rank numbers.

    Parameters
    ----------
    resume_names : list[str]
        Ordered list of resume identifiers — these can be filenames
        (``"john_doe.pdf"``), candidate names (``"John Doe"``), or any
        unique string label.  Must be the same length as
        ``similarity_scores``.
    similarity_scores : list[float]
        Cosine similarity scores in ``[0.0, 1.0]``, one per resume.
        ``similarity_scores[i]`` must correspond to ``resume_names[i]``.
    top_n : int or None, optional
        If provided, return only the top ``top_n`` ranked candidates.
        Defaults to ``None`` (return all candidates, ranked).

    Returns
    -------
    list[dict]
        List of candidate dictionaries sorted by ``similarity_score``
        descending.  Each entry contains:

        .. code-block:: python

            {
                "rank":             int,    # 1-based (1 = best match)
                "candidate_name":   str,    # value from resume_names
                "similarity_score": float,  # rounded to 4 decimal places
            }

    Raises
    ------
    TypeError
        If ``resume_names`` is not a list or ``similarity_scores`` is
        not a list.
    ValueError
        If either list is empty, their lengths do not match, any score
        falls outside ``[0.0, 1.0]``, or ``top_n`` is not a positive int.

    Examples
    --------
    >>> names  = ["Alice", "Bob", "Carol"]
    >>> scores = [0.91, 0.45, 0.76]
    >>> rank_candidates(names, scores)
    [
        {'rank': 1, 'candidate_name': 'Alice', 'similarity_score': 0.91},
        {'rank': 2, 'candidate_name': 'Carol', 'similarity_score': 0.76},
        {'rank': 3, 'candidate_name': 'Bob',   'similarity_score': 0.45},
    ]
    """
    # ── Input validation ─────────────────────────────────────────────────
    _validate_inputs(resume_names, similarity_scores, top_n)

    # ── Combine into unsorted candidate records ───────────────────────────
    candidates: list[dict] = [
        {
            "rank":             0,                          # assigned after sort
            "candidate_name":   name,
            "similarity_score": round(float(score), 4),
        }
        for name, score in zip(resume_names, similarity_scores)
    ]

    # ── Sort highest similarity first ─────────────────────────────────────
    candidates.sort(key=lambda c: c["similarity_score"], reverse=True)

    # ── Assign 1-based ranks ──────────────────────────────────────────────
    for position, candidate in enumerate(candidates, start=1):
        candidate["rank"] = position

    # ── Apply top_n filter ────────────────────────────────────────────────
    if top_n is not None:
        candidates = candidates[:top_n]

    logger.info(
        "Ranked %d candidate(s). Top candidate: '%s' (score: %.4f).",
        len(candidates),
        candidates[0]["candidate_name"],
        candidates[0]["similarity_score"],
    )

    return candidates


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _validate_inputs(
    resume_names: list[str],
    similarity_scores: list[float],
    top_n: int | None,
) -> None:
    """
    Validate all inputs to ``rank_candidates`` before any processing.

    Centralising validation here keeps the main function readable and
    makes it straightforward to extend rules in the future.

    Parameters
    ----------
    resume_names : list[str]
        Candidate name / filename identifiers.
    similarity_scores : list[float]
        Cosine similarity scores, one per resume.
    top_n : int or None
        Optional result limit.

    Raises
    ------
    TypeError
        If either list argument has the wrong type.
    ValueError
        If lists are empty, mismatched, contain invalid scores, or
        ``top_n`` is not a positive integer.
    """
    # Type checks
    if not isinstance(resume_names, list):
        raise TypeError(
            f"'resume_names' must be a list, "
            f"got {type(resume_names).__name__!r}."
        )
    if not isinstance(similarity_scores, list):
        raise TypeError(
            f"'similarity_scores' must be a list, "
            f"got {type(similarity_scores).__name__!r}."
        )

    # Empty list checks
    if not resume_names:
        raise ValueError("'resume_names' is empty — no candidates to rank.")
    if not similarity_scores:
        raise ValueError("'similarity_scores' is empty — no scores to rank by.")

    # Length mismatch check
    if len(resume_names) != len(similarity_scores):
        raise ValueError(
            f"Length mismatch: 'resume_names' has {len(resume_names)} item(s) "
            f"but 'similarity_scores' has {len(similarity_scores)} item(s). "
            "Both lists must be the same length."
        )

    # Individual name type check
    invalid_names = [
        (i, n) for i, n in enumerate(resume_names) if not isinstance(n, str)
    ]
    if invalid_names:
        raise TypeError(
            f"All items in 'resume_names' must be strings. "
            f"Invalid entries: {invalid_names}"
        )

    # Score range check — cosine similarity must be in [0, 1]
    invalid_scores = [
        (i, s) for i, s in enumerate(similarity_scores)
        if not isinstance(s, (int, float)) or not (0.0 <= float(s) <= 1.0)
    ]
    if invalid_scores:
        raise ValueError(
            f"All similarity scores must be numeric values in [0.0, 1.0]. "
            f"Invalid entries (index, value): {invalid_scores}"
        )

    # top_n validation
    if top_n is not None:
        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError(
                f"'top_n' must be a positive integer, got {top_n!r}."
            )


def _format_table(ranked: list[dict]) -> str:
    """
    Format ranked candidates as a human-readable table string.

    Parameters
    ----------
    ranked : list[dict]
        Output from ``rank_candidates()``.

    Returns
    -------
    str
        A fixed-width table with rank, score bar, score, and name columns.
    """
    MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}
    BAR_WIDTH = 30

    lines = [
        f"  {'Rank':<6} {'Score':<8} {'Match':<{BAR_WIDTH + 2}} Candidate",
        "  " + "─" * 70,
    ]

    for entry in ranked:
        rank   = entry["rank"]
        name   = entry["candidate_name"]
        score  = entry["similarity_score"]
        medal  = MEDALS.get(rank, "  ")
        bar    = "█" * int(score * BAR_WIDTH)
        pct    = f"{score * 100:5.1f}%"

        lines.append(
            f"  {rank:<6} {pct:<8} {bar:<{BAR_WIDTH}}   {medal} {name}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo — standalone run
# Run:  python ranking.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 62)
    print("  AI RESUME INTELLIGENCE SYSTEM — Ranking Module Demo")
    print("=" * 62)

    # ── Example 1: Basic ranking ─────────────────────────────────────────
    print("\n[EXAMPLE 1]  Basic ranking — 3 candidates\n")

    resume_names = ["resume1", "resume2", "resume3"]
    scores       = [0.91, 0.45, 0.76]

    ranked = rank_candidates(resume_names, scores)

    for entry in ranked:
        print(
            f"  Rank {entry['rank']} | "
            f"Score: {entry['similarity_score']:.2f} | "
            f"{entry['candidate_name']}"
        )

    # ── Example 2: Realistic candidate pool ──────────────────────────────
    print("\n[EXAMPLE 2]  Realistic candidate pool — 7 candidates\n")

    candidate_pool = [
        ("Alice Johnson",   0.91),
        ("Bob Martinez",    0.45),
        ("Carol Smith",     0.76),
        ("David Lee",       0.88),
        ("Eva Patel",       0.63),
        ("Frank Chen",      0.55),
        ("Grace Kim",       0.82),
    ]

    names_list  = [c[0] for c in candidate_pool]
    scores_list = [c[1] for c in candidate_pool]

    ranked_all = rank_candidates(names_list, scores_list)
    print(_format_table(ranked_all))

    # ── Example 3: top_n filter ───────────────────────────────────────────
    print("\n[EXAMPLE 3]  Top-3 shortlist only\n")

    top3 = rank_candidates(names_list, scores_list, top_n=3)
    print(_format_table(top3))

    # ── Example 4: Validation error handling ─────────────────────────────
    print("\n[EXAMPLE 4]  Validation — mismatched list lengths\n")

    try:
        rank_candidates(["Alice", "Bob"], [0.9])   # deliberate mismatch
    except ValueError as err:
        print(f"  Caught expected error → {err}")

    # ── Full output dict ──────────────────────────────────────────────────
    print("\n[EXAMPLE 5]  Raw output dictionary structure\n")
    for entry in top3:
        print(f"  {entry}")

    print("\n" + "=" * 62)
    print("  Pipeline complete — ranked candidates ready for reporting.")
    print("=" * 62)