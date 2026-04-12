"""
skill_gap.py
------------
Module 7 of the AI Resume Intelligence System.

Compares the skills required by a job description against those present
in a candidate's resume and returns a structured gap analysis: which
skills the candidate already has, and which they still need to acquire.

This output drives two key product features:
    1. Recruiter view  — see at a glance how well a candidate fits a role.
    2. Candidate view  — receive a personalised upskilling roadmap.

Full pipeline
-------------
resume file
    └─► resume_parser.extract_text()             — raw text
        └─► preprocessing.preprocess_text()      — cleaned tokens
            └─► skill_extractor.extract_skills()  — candidate skills list
                └─► embedding.generate_embedding() — 384-d vector
                    └─► similarity.rank_resumes()  — similarity scores
                        └─► ranking.rank_candidates() — ranked list
                            └─► skill_gap.analyze_skill_gap() ◄── YOU ARE HERE

Dependencies
------------
    None — standard library only.
"""

import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_skill_gap(
    job_skills: list[str],
    candidate_skills: list[str],
) -> dict:
    """
    Analyse the skill gap between a job description and a candidate's resume.

    Compares two skill lists and partitions the job's required skills into
    two groups:

    - **matched_skills** — skills the candidate already possesses.
    - **missing_skills** — skills the job requires that the candidate lacks.

    Both output lists are deduplicated and sorted alphabetically so results
    are deterministic and easy to display or diff across candidates.

    Parameters
    ----------
    job_skills : list[str]
        Skills extracted from the job description via
        ``skill_extractor.extract_skills()``.  May contain mixed case;
        normalisation is applied internally.
    candidate_skills : list[str]
        Skills extracted from the candidate's resume via
        ``skill_extractor.extract_skills()``.  May contain mixed case;
        normalisation is applied internally.

    Returns
    -------
    dict
        A gap-analysis dictionary with the following structure:

        .. code-block:: python

            {
                "matched_skills": list[str],   # sorted, deduplicated
                "missing_skills": list[str],   # sorted, deduplicated
            }

        ``matched_skills`` ∪ ``missing_skills`` == unique(job_skills).

    Raises
    ------
    TypeError
        If either argument is not a list.
    ValueError
        If ``job_skills`` is empty (there is nothing to compare against).
        An empty ``candidate_skills`` list is allowed — it means every
        job skill is missing, which is a valid and informative result.

    Examples
    --------
    >>> job_skills       = ["python", "machine learning", "docker", "aws"]
    >>> candidate_skills = ["python", "docker", "sql"]
    >>> analyze_skill_gap(job_skills, candidate_skills)
    {
        'matched_skills': ['docker', 'python'],
        'missing_skills': ['aws', 'machine learning'],
    }

    Notes
    -----
    Skills present in ``candidate_skills`` but *not* in ``job_skills`` are
    intentionally excluded from the output — they are irrelevant to this
    role's gap analysis (though they may matter for other roles).
    """
    # ── Validation ───────────────────────────────────────────────────────
    _validate_inputs(job_skills, candidate_skills)

    # ── Normalise: strip whitespace + lowercase ───────────────────────────
    # Using sets for O(1) membership testing during comparison.
    job_set       = _normalise_to_set(job_skills)
    candidate_set = _normalise_to_set(candidate_skills)

    # ── Core set operations ───────────────────────────────────────────────
    matched: set[str] = job_set & candidate_set   # intersection
    missing: set[str] = job_set - candidate_set   # relative complement

    # ── Build output: sort for deterministic, display-ready results ───────
    result = {
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
    }

    logger.info(
        "Skill gap analysis complete — matched: %d, missing: %d.",
        len(result["matched_skills"]),
        len(result["missing_skills"]),
    )
    return result


def match_rate(gap_analysis: dict) -> float:
    """
    Compute the percentage of job-required skills the candidate already has.

    A convenience metric derived from the output of ``analyze_skill_gap``,
    useful for dashboards and summary reports.

    Parameters
    ----------
    gap_analysis : dict
        Dictionary returned by ``analyze_skill_gap()``.

    Returns
    -------
    float
        Match rate in ``[0.0, 100.0]``, rounded to two decimal places.
        Returns ``0.0`` if no job skills are present (guards division by zero).

    Examples
    --------
    >>> result = analyze_skill_gap(["python", "docker", "aws"], ["python"])
    >>> match_rate(result)
    33.33
    """
    matched = len(gap_analysis.get("matched_skills", []))
    missing = len(gap_analysis.get("missing_skills", []))
    total   = matched + missing

    if total == 0:
        return 0.0

    return round((matched / total) * 100, 2)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _normalise_to_set(skills: list[str]) -> set[str]:
    """
    Strip whitespace, lowercase, and deduplicate a list of skill strings.

    Parameters
    ----------
    skills : list[str]
        Raw skill list (may contain duplicates or mixed case).

    Returns
    -------
    set[str]
        Normalised, deduplicated skill set.
    """
    return {s.strip().lower() for s in skills if isinstance(s, str) and s.strip()}


def _validate_inputs(job_skills: list[str], candidate_skills: list[str]) -> None:
    """
    Validate inputs to ``analyze_skill_gap`` before processing.

    Parameters
    ----------
    job_skills : list[str]
        Required skills from the job description.
    candidate_skills : list[str]
        Skills present in the candidate's resume.

    Raises
    ------
    TypeError
        If either argument is not a list.
    ValueError
        If ``job_skills`` is empty.
    """
    if not isinstance(job_skills, list):
        raise TypeError(
            f"'job_skills' must be a list, got {type(job_skills).__name__!r}."
        )
    if not isinstance(candidate_skills, list):
        raise TypeError(
            f"'candidate_skills' must be a list, "
            f"got {type(candidate_skills).__name__!r}."
        )
    if not job_skills:
        raise ValueError(
            "'job_skills' is empty — provide at least one required skill "
            "to perform a meaningful gap analysis."
        )
        # Note: empty candidate_skills is intentionally allowed — it simply
        # means every job skill is missing, which is valid data.


def _format_gap_report(
    gap: dict,
    candidate_name: str = "Candidate",
    job_title: str = "Role",
) -> str:
    """
    Format a gap analysis dict as a human-readable report string.

    Parameters
    ----------
    gap : dict
        Output from ``analyze_skill_gap()``.
    candidate_name : str
        Label for the candidate (used in heading).
    job_title : str
        Label for the job role (used in heading).

    Returns
    -------
    str
        Multi-line formatted report.
    """
    matched = gap["matched_skills"]
    missing = gap["missing_skills"]
    rate    = match_rate(gap)

    tick  = "✔"
    cross = "✘"

    lines = [
        f"  Candidate : {candidate_name}",
        f"  Role      : {job_title}",
        f"  Match rate: {rate}%",
        "",
        f"  {tick}  Matched Skills ({len(matched)})",
    ]
    if matched:
        lines += [f"       • {s}" for s in matched]
    else:
        lines.append("       (none)")

    lines += ["", f"  {cross}  Missing Skills ({len(missing)})"]
    if missing:
        lines += [f"       • {s}" for s in missing]
    else:
        lines.append("       (none — candidate meets all requirements!)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo — standalone run
# Run:  python skill_gap.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    DIVIDER = "=" * 62

    print(DIVIDER)
    print("  AI RESUME INTELLIGENCE SYSTEM — Skill Gap Module Demo")
    print(DIVIDER)

    # ── Example 1: Basic usage (from requirements) ────────────────────────
    print("\n[EXAMPLE 1]  Basic skill gap analysis\n")

    job_skills       = ["python", "machine learning", "docker", "aws"]
    candidate_skills = ["python", "docker"]

    result = analyze_skill_gap(job_skills, candidate_skills)

    print(f"  Job skills       : {job_skills}")
    print(f"  Candidate skills : {candidate_skills}\n")
    print(f"  Matched Skills   : {result['matched_skills']}")
    print(f"  Missing Skills   : {result['missing_skills']}")
    print(f"  Match Rate       : {match_rate(result)}%")

    # ── Example 2: Formatted report — strong candidate ────────────────────
    print(f"\n{DIVIDER}")
    print("[EXAMPLE 2]  Formatted report — strong candidate\n")

    job_skills_2 = [
        "python", "machine learning", "tensorflow", "sql",
        "docker", "aws", "deep learning",
    ]
    strong_candidate = [
        "Python", "Machine Learning", "TensorFlow",  # mixed case (normalised)
        "SQL", "Docker", "AWS", "React",              # React is extra — ignored
    ]

    gap2 = analyze_skill_gap(job_skills_2, strong_candidate)
    print(_format_gap_report(gap2, candidate_name="Alice Johnson",
                             job_title="Senior ML Engineer"))

    # ── Example 3: Formatted report — weak candidate ─────────────────────
    print(f"\n{DIVIDER}")
    print("[EXAMPLE 3]  Formatted report — weak candidate\n")

    weak_candidate = ["python", "sql"]
    gap3 = analyze_skill_gap(job_skills_2, weak_candidate)
    print(_format_gap_report(gap3, candidate_name="Bob Martinez",
                             job_title="Senior ML Engineer"))

    # ── Example 4: Perfect match ──────────────────────────────────────────
    print(f"\n{DIVIDER}")
    print("[EXAMPLE 4]  Perfect match — candidate has all required skills\n")

    gap4 = analyze_skill_gap(job_skills_2, job_skills_2)
    print(_format_gap_report(gap4, candidate_name="Carol Smith",
                             job_title="Senior ML Engineer"))

    # ── Example 5: Validation error handling ─────────────────────────────
    print(f"\n{DIVIDER}")
    print("[EXAMPLE 5]  Validation — empty job_skills list\n")

    try:
        analyze_skill_gap([], ["python"])
    except ValueError as err:
        print(f"  Caught expected error → {err}")

    # ── Example 6: Raw dict output ────────────────────────────────────────
    print(f"\n{DIVIDER}")
    print("[EXAMPLE 6]  Raw dictionary output structure\n")

    raw = analyze_skill_gap(
        ["python", "machine learning", "docker", "aws"],
        ["python", "docker"],
    )
    for key, value in raw.items():
        print(f"  {key!r}: {value}")

    print(f"\n{DIVIDER}")
    print("  Pipeline complete — gap analysis ready for reporting.")
    print(DIVIDER)
    