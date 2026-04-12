"""
skill_extractor.py
------------------
Module 3 of the AI Resume Intelligence System.

Loads a curated skills vocabulary from a CSV file and extracts
every skill that appears in cleaned resume text produced by
preprocessing.py.

Design notes
------------
- Multi-word skills (e.g. "machine learning") are matched against the
  *full cleaned string*, not individual tokens, so phrase boundaries are
  respected.
- Single-word skills are matched as whole words via regex word-boundaries
  to avoid false positives (e.g. "r" matching inside "researcher").
- Matching is case-insensitive; the skills list is normalised to lowercase
  at load time, and input text is lowercased before matching.
- Results are de-duplicated and sorted alphabetically for deterministic output.

Full pipeline
-------------
resume file
    └─► resume_parser.extract_text()       — raw text
        └─► preprocessing.preprocess_text() — cleaned token string
            └─► skill_extractor.load_skills()      — skills vocabulary
                └─► skill_extractor.extract_skills() — matched skills list

Dependencies
------------
    pip install pandas
"""

import re
import pandas as pd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_skills(file_path: str = "data/skills.csv") -> list[str]:
    """
    Load the skills vocabulary from a CSV file.

    The CSV must contain a column named ``skill``. All values are
    stripped of surrounding whitespace and converted to lowercase so
    that matching is case-insensitive.

    Parameters
    ----------
    file_path : str
        Path to the skills CSV file.
        Defaults to ``"data/skills.csv"``.

    Returns
    -------
    list[str]
        Sorted list of unique, lowercase skill strings.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at ``file_path``.
    ValueError
        If the CSV does not contain a ``"skill"`` column.

    Examples
    --------
    >>> skills = load_skills("data/skills.csv")
    >>> print(skills[:3])
    ['aws', 'deep learning', 'docker']
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Skills CSV not found at '{file_path}'. "
            "Ensure the file exists and the path is correct."
        )

    if "skill" not in df.columns:
        raise ValueError(
            f"Expected a column named 'skill' in '{file_path}', "
            f"but found: {list(df.columns)}"
        )

    # Normalise: strip whitespace → lowercase → drop nulls → deduplicate
    skills = (
        df["skill"]
        .dropna()
        .str.strip()
        .str.lower()
        .unique()
        .tolist()
    )

    return sorted(skills)


def extract_skills(text: str, skills_list: list[str]) -> list[str]:
    """
    Extract skills that appear in cleaned resume text.

    Matching strategy
    -----------------
    - The input ``text`` is lowercased so matching is case-insensitive.
    - **Multi-word skills** (e.g. ``"machine learning"``) are searched as
      exact sub-phrases using ``re.search``.
    - **Single-word skills** (e.g. ``"python"``) are matched at whole-word
      boundaries (``\\b``) to prevent partial hits such as ``"r"`` matching
      inside ``"researcher"``.
    - Duplicates are removed; results are returned sorted alphabetically.

    Parameters
    ----------
    text : str
        Cleaned resume text produced by ``preprocessing.preprocess_text()``.
    skills_list : list[str]
        Vocabulary returned by ``load_skills()``.

    Returns
    -------
    list[str]
        Sorted list of unique skill strings found in ``text``.

    Raises
    ------
    TypeError
        If ``text`` is not a string or ``skills_list`` is not a list.
    ValueError
        If ``text`` is empty or ``skills_list`` is empty.

    Examples
    --------
    >>> skills = load_skills()
    >>> extract_skills("python sql machine learning docker", skills)
    ['docker', 'machine learning', 'python', 'sql']
    """
    # --- Input validation ---
    if not isinstance(text, str):
        raise TypeError(f"'text' must be a str, got {type(text).__name__!r}.")
    if not isinstance(skills_list, list):
        raise TypeError(f"'skills_list' must be a list, got {type(skills_list).__name__!r}.")
    if not text.strip():
        raise ValueError("'text' is empty — nothing to extract skills from.")
    if not skills_list:
        raise ValueError("'skills_list' is empty — no skills to match against.")

    normalised_text = text.lower()
    matched: set[str] = set()

    for skill in skills_list:
        if _skill_present(skill, normalised_text):
            matched.add(skill)

    return sorted(matched)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _skill_present(skill: str, text: str) -> bool:
    """
    Return True if ``skill`` appears in ``text``.

    Uses whole-word boundaries for single-word skills and plain phrase
    search for multi-word skills to maximise precision.

    Parameters
    ----------
    skill : str
        A single lowercase skill string (may contain spaces).
    text : str
        The lowercase resume text to search within.

    Returns
    -------
    bool
    """
    if " " in skill:
        # Multi-word skill: match the exact phrase anywhere in the text.
        # re.escape handles any special regex characters in skill names (e.g. "c++").
        pattern = re.escape(skill)
    else:
        # Single-word skill: require word boundaries to avoid partial matches.
        # Example: skill="r" must NOT match inside "researcher".
        pattern = r"\b" + re.escape(skill) + r"\b"

    return bool(re.search(pattern, text))


# ---------------------------------------------------------------------------
# Demo — end-to-end pipeline run
# Run:  python skill_extractor.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import sys

    # ── Inline fallback so the demo works without the other modules ──────
    # In production, replace these two blocks with real module imports:
    #
    #   from modules.resume_parser  import extract_text
    #   from modules.preprocessing  import preprocess_text
    #
    def _mock_extract_text(_path: str) -> str:  # noqa: D401
        """Simulates resume_parser.extract_text() output."""
        return """
        Jane Smith | jane@email.com | github.com/janesmith

        SUMMARY
        Data Scientist with 5 years of experience in Machine Learning,
        Deep Learning, and NLP. Proficient in Python, TensorFlow, and PyTorch.
        Deployed models on AWS using Docker and Kubernetes.

        SKILLS
        Python, SQL, Java, R, TensorFlow, PyTorch, Scikit-learn
        AWS, GCP, Docker, Kubernetes, React, Git

        EXPERIENCE
        Data Scientist — AI Solutions Ltd  (2020 – Present)
        - Built deep learning models for image classification (TensorFlow).
        - Designed ETL pipelines with SQL and Apache Spark.
        - Containerised services using Docker; orchestrated with Kubernetes.
        - Delivered REST APIs consumed by a React front-end.
        """

    def _mock_preprocess(text: str) -> str:
        """Simulates preprocessing.preprocess_text() output (lowercase + basic clean)."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)   # remove punctuation
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # ── Resolve paths relative to this file ─────────────────────────────
    base_dir   = os.path.dirname(os.path.abspath(__file__))
    # Walk up until we find the project root (contains "data/") or give up
    project_root = base_dir
    for _ in range(4):
        if os.path.isdir(os.path.join(project_root, "data")):
            break
        project_root = os.path.dirname(project_root)

    skills_csv = os.path.join(project_root, "data", "skills.csv")

    # ── If no real CSV exists, create an in-memory demo CSV ─────────────
    if not os.path.exists(skills_csv):
        import io
        import csv as _csv

        DEMO_SKILLS = [
            "python", "java", "sql", "r", "scala",
            "machine learning", "deep learning", "nlp",
            "tensorflow", "pytorch", "scikit-learn",
            "aws", "gcp", "azure",
            "docker", "kubernetes",
            "react", "node.js",
            "spark", "hadoop",
            "git", "linux",
        ]
        _buf = io.StringIO()
        _w   = _csv.writer(_buf)
        _w.writerow(["skill"])
        _w.writerows([[s] for s in DEMO_SKILLS])
        _buf.seek(0)

        # Monkey-patch load_skills to read from the buffer
        import pandas as _pd
        skills_list = sorted({s.strip().lower() for s in DEMO_SKILLS})
        print(f"[demo] No skills CSV found at '{skills_csv}' — using built-in demo skills.\n")
    else:
        skills_list = load_skills(skills_csv)
        print(f"[demo] Loaded {len(skills_list)} skills from '{skills_csv}'.\n")

    # ── Run the pipeline ─────────────────────────────────────────────────
    print("=" * 62)
    print("  AI RESUME INTELLIGENCE SYSTEM — Skill Extractor Demo")
    print("=" * 62)

    raw_text     = _mock_extract_text("data/resumes/jane_smith.pdf")
    cleaned_text = _mock_preprocess(raw_text)

    print("\n[STEP 1 — RAW TEXT  (resume_parser output)]\n")
    print(raw_text.strip())

    print("\n[STEP 2 — CLEANED TEXT  (preprocessing output)]\n")
    print(cleaned_text)

    print("\n[STEP 3 — SKILL EXTRACTION]\n")
    found_skills = extract_skills(cleaned_text, skills_list)

    if found_skills:
        for skill in found_skills:
            print(f"  ✔  {skill}")
    else:
        print("  (no matching skills found)")

    print(f"\n[RESULT]  {len(found_skills)} skill(s) extracted: {found_skills}")
    print("=" * 62)