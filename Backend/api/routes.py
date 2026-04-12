"""
routes.py
---------
FastAPI router for the AI Resume Intelligence System.

Exposes two endpoints:

    POST /analyze        — single resume vs. job description
    POST /analyze-batch  — multiple resumes ranked against a job description

Both endpoints run the full 8-module NLP pipeline and return structured
JSON responses ready for consumption by a frontend or downstream service.

Request lifecycles
------------------
POST /analyze
    UploadFile (resume) + Form (job_description)
        └─► resume_parser   → raw text
        └─► preprocessing   → cleaned tokens
        └─► skill_extractor → resume skills & job skills
        └─► embedding       → SBERT vectors
        └─► similarity      → cosine similarity score
        └─► skill_gap       → matched / missing skills
        └─► JSON response

POST /analyze-batch
    List[UploadFile] (resumes) + Form (job_description)
        └─► [per resume] resume_parser → preprocessing → skill_extractor → embedding
        └─► similarity      → per-resume cosine scores
        └─► ranking         → sorted candidate list
        └─► skill_gap       → per-resume gap analysis
        └─► JSON response

Dependencies
------------
    pip install fastapi python-multipart PyPDF2 python-docx
    pip install sentence-transformers scikit-learn nltk pandas
"""

import os
import logging
import tempfile
from pathlib import Path
from typing import List, Annotated   # required for Swagger multi-file upload support

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

# ── Internal pipeline modules ────────────────────────────────────────────────
from backend.modules.resume_parser    import extract_text
from backend.modules.preprocessing    import preprocess_text
from backend.modules.skill_extractor  import load_skills, extract_skills
from backend.modules.embedding        import generate_embedding
from backend.modules.similarity       import compute_similarity
from backend.modules.ranking          import rank_candidates
from backend.modules.skill_gap        import analyze_skill_gap
from backend.models.sbert_model       import load_sbert_model

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SKILLS_CSV_PATH: str = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "skills.csv")
)

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx"})
MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024   # 10 MB per file
MAX_BATCH_SIZE: int = 20                       # max resumes per batch request

# ---------------------------------------------------------------------------
# Startup: load shared resources once at module import time.
# These singletons are reused across every request — no reload overhead.
# ---------------------------------------------------------------------------

router = APIRouter()

# Load skills vocabulary from CSV
try:
    _skills_list: list[str] = load_skills(SKILLS_CSV_PATH)
    logger.info("Skills vocabulary loaded: %d skills from '%s'.",
                len(_skills_list), SKILLS_CSV_PATH)
except Exception as exc:
    logger.warning(
        "Could not load skills CSV ('%s'): %s — "
        "skill extraction will return empty lists.", SKILLS_CSV_PATH, exc
    )
    _skills_list = []

# Load SBERT model singleton (defined in sbert_model.py)
try:
    _model = load_sbert_model()
    logger.info("SBERT model loaded and ready.")
except Exception as exc:
    logger.error("SBERT model failed to load at startup: %s", exc)
    _model = None


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _check_model_available() -> None:
    """
    Guard function — raise HTTP 503 if the SBERT model failed to load.

    Call this at the top of every endpoint before any pipeline work.
    """
    if _model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The embedding model is currently unavailable. "
                "Please try again later or contact support."
            ),
        )


def _validate_resume_file(file: UploadFile) -> None:
    """
    Validate a single uploaded resume file (name + extension only).

    Content-type headers are intentionally not trusted; extension
    check is sufficient for this internal API.

    Parameters
    ----------
    file : UploadFile
        Incoming multipart file upload.

    Raises
    ------
    HTTPException(400)  — filename is missing or empty.
    HTTPException(415)  — extension is not .pdf or .docx.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file has no filename.",
        )
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{ext}' for '{file.filename}'. "
                "Only .pdf and .docx resumes are accepted."
            ),
        )


async def _read_and_validate_content(file: UploadFile) -> bytes:
    """
    Read raw bytes from an upload and enforce the file size limit.

    Parameters
    ----------
    file : UploadFile
        Extension-validated multipart upload.

    Returns
    -------
    bytes
        Raw file content.

    Raises
    ------
    HTTPException(413)  — file exceeds MAX_FILE_SIZE_BYTES.
    HTTPException(500)  — file could not be read from the request.
    """
    try:
        contents = await file.read()
    except Exception as exc:
        logger.exception("Failed to read '%s': %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not read uploaded file '{file.filename}'.",
        ) from exc

    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"'{file.filename}' exceeds the "
                f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB size limit."
            ),
        )
    return contents


def _write_temp_file(contents: bytes, suffix: str) -> str:
    """
    Write bytes to a named temporary file and return its absolute path.

    Created with ``delete=False`` so callers can pass the path to other
    functions.  Callers MUST delete the file themselves (use a finally block).

    Parameters
    ----------
    contents : bytes
        Raw file data.
    suffix : str
        File extension for the temp file (e.g. '.pdf').

    Returns
    -------
    str
        Absolute path of the created temporary file.

    Raises
    ------
    HTTPException(500)  — disk write failure.
    """
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(contents)
            return tmp.name
    except OSError as exc:
        logger.exception("Disk write failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server could not save the uploaded file.",
        ) from exc


def _safe_delete(path: str) -> None:
    """
    Delete a file quietly, emitting a warning log if it fails.

    Parameters
    ----------
    path : str
        Absolute path to the file to remove.
    """
    try:
        if os.path.exists(path):
            os.remove(path)
            logger.debug("Deleted temp file: '%s'.", path)
    except OSError as exc:
        logger.warning("Could not delete temp file '%s': %s", path, exc)


def _run_pipeline_for_resume(
    tmp_path: str,
    cleaned_jd: str,
    jd_skills: list[str],
    jd_embedding: np.ndarray,
) -> dict:
    """
    Execute the full NLP pipeline for a single resume file.

    Shared by both /analyze and /analyze-batch so logic is defined once.

    Steps
    -----
    1. Parse raw text from the temp file.
    2. Preprocess (clean) the resume text.
    3. Extract skills from the cleaned text.
    4. Generate SBERT embedding for the resume.
    5. Compute cosine similarity using the pre-computed JD embedding.
    6. Analyse skill gap.

    Parameters
    ----------
    tmp_path : str
        Path to the temporary resume file on disk.
    cleaned_jd : str
        Pre-processed job description text (computed once by the caller).
    jd_skills : list[str]
        Skills extracted from the job description (computed once by the caller).
    jd_embedding : numpy.ndarray
        SBERT embedding of the job description (computed once by the caller
        and reused across all resumes — avoids redundant inference calls).

    Returns
    -------
    dict
        Pipeline output including a ``resume_embedding`` key used by the
        batch endpoint for ranking (stripped before returning to the client).

    Raises
    ------
    HTTPException(422)  — text extraction failed or file is empty/scanned.
    """
    # Step 1: Extract raw text from the resume file
    try:
        raw_text: str = extract_text(tmp_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Text extraction failed: {exc}. "
                "Ensure the file is a valid, non-password-protected PDF or DOCX."
            ),
        ) from exc

    if not raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "No text could be extracted from this resume. "
                "The file may be scanned/image-based or completely empty."
            ),
        )

    # Step 2: Clean and normalise the resume text
    cleaned_resume: str = preprocess_text(raw_text)

    # Step 3: Extract technical skills from the cleaned resume text
    resume_skills: list[str] = extract_skills(cleaned_resume, _skills_list)

    # Step 4: Generate a 384-dimensional SBERT embedding for the resume
    resume_embedding = generate_embedding(cleaned_resume, _model)

    # Step 5: Compute cosine similarity using the caller-supplied JD embedding.
    # The JD embedding is computed ONCE per request (in the endpoint) and passed
    # in here — it is never recomputed per resume, even in batch mode.
    similarity_score: float = compute_similarity(resume_embedding, jd_embedding)

    # Step 6: Identify matched and missing skills
    gap: dict = analyze_skill_gap(
        job_skills       = jd_skills if jd_skills else ["n/a"],
        candidate_skills = resume_skills,
    )

    return {
        "similarity_score": round(similarity_score, 4),
        "resume_skills":    resume_skills,
        "job_skills":       jd_skills,
        "matched_skills":   gap["matched_skills"],
        "missing_skills":   gap["missing_skills"],
        "resume_embedding": resume_embedding,   # internal use only; stripped before response
    }


# ---------------------------------------------------------------------------
# Endpoint 1 — POST /analyze  (single resume)
# ---------------------------------------------------------------------------

@router.post(
    "/analyze",
    summary="Analyse a single resume against a job description",
    response_description="Similarity score, extracted skills, and skill gap",
    status_code=status.HTTP_200_OK,
)
async def analyze_resume(
    resume: UploadFile = File(
        ...,
        description="Candidate resume (.pdf or .docx, max 10 MB).",
    ),
    job_description: str = Form(
        ...,
        min_length=10,
        description="Full plain-text job description.",
    ),
) -> JSONResponse:
    """
    Run the full AI pipeline for a single resume and return an analysis report.

    Parameters
    ----------
    resume : UploadFile
        Resume file in PDF or DOCX format (max 10 MB).
    job_description : str
        Plain-text job description (minimum 10 characters).

    Returns
    -------
    JSONResponse — HTTP 200

        .. code-block:: json

            {
                "similarity_score": 0.82,
                "resume_skills":   ["docker", "python", "sql"],
                "job_skills":      ["aws", "docker", "machine learning", "python"],
                "matched_skills":  ["docker", "python"],
                "missing_skills":  ["aws", "machine learning"]
            }

    Error responses
    ---------------
    400  — missing or invalid filename.
    413  — file exceeds 10 MB.
    415  — unsupported file type.
    422  — text extraction failed or resume is empty/scanned.
    503  — SBERT model unavailable.
    500  — unexpected server error.
    """
    _check_model_available()
    _validate_resume_file(resume)

    tmp_path: str | None = None

    try:
        # Persist the upload to a temp file for the parser
        contents = await _read_and_validate_content(resume)
        tmp_path = _write_temp_file(contents, Path(resume.filename).suffix.lower())
        logger.info("Analyzing resume: '%s'.", resume.filename)

        # Pre-process the job description once and generate its embedding.
        # Both are passed into the pipeline helper so they are never recomputed.
        cleaned_jd: str      = preprocess_text(job_description)
        jd_skills: list[str] = extract_skills(cleaned_jd, _skills_list)
        jd_embedding         = generate_embedding(cleaned_jd, _model)
        logger.info("JD embedding computed (dim=%d).", len(jd_embedding))

        # Run the full pipeline, supplying the pre-computed JD embedding
        result: dict = _run_pipeline_for_resume(tmp_path, cleaned_jd, jd_skills, jd_embedding)

        # Remove internal embedding key — not needed in the API response
        result.pop("resume_embedding", None)

        logger.info(
            "Analysis complete — '%s': score=%.4f, matched=%d, missing=%d.",
            resume.filename,
            result["similarity_score"],
            len(result["matched_skills"]),
            len(result["missing_skills"]),
        )
        return JSONResponse(content=result, status_code=status.HTTP_200_OK)

    except HTTPException:
        raise   # pass through known HTTP errors unchanged

    except Exception as exc:
        logger.exception("Unhandled error in /analyze: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred. Please try again.",
        ) from exc

    finally:
        # Always remove the temp file — even if an exception occurred
        if tmp_path:
            _safe_delete(tmp_path)


# ---------------------------------------------------------------------------
# Endpoint 2 — POST /analyze-batch  (multiple resumes, ranked)
# ---------------------------------------------------------------------------

from typing import List
from fastapi import UploadFile, File, Form

@router.post(
    "/analyze-batch",
    summary="Rank multiple resumes against a job description",
    response_description="Ranked candidate list with similarity scores and skill gaps",
)
async def analyze_batch(
    resumes: List[UploadFile] = File(
        ..., description="One or more resume files (.pdf or .docx, max 10 MB each)"
    ),
    job_description: str = Form(
        ..., min_length=10, description="Full plain-text job description"
    ),
):
    """
    Process multiple resumes and return a ranked shortlist.

    Each resume goes through the full NLP pipeline independently.
    Candidates are then ranked by semantic similarity using
    ``ranking.rank_candidates()``.  Resumes that fail to parse are
    recorded in ``failed_files`` and do not block the rest of the batch.

    Parameters
    ----------
    resumes : List[UploadFile]
        Between 1 and 20 resume files (PDF or DOCX).
    job_description : str
        Plain-text job description (minimum 10 characters).

    Returns
    -------
    JSONResponse — HTTP 200

        .. code-block:: json

            {
                "total_resumes": 3,
                "processed": 3,
                "failed": 0,
                "job_skills": ["aws", "docker", "python"],
                "ranked_candidates": [
                    {
                        "rank": 1,
                        "filename": "alice.pdf",
                        "similarity_score": 0.91,
                        "resume_skills":  ["docker", "python"],
                        "matched_skills": ["docker", "python"],
                        "missing_skills": ["aws"]
                    }
                ]
            }

    Error responses
    ---------------
    400  — no files uploaded, batch too large, or invalid filename.
    413  — one or more files exceed 10 MB.
    415  — one or more files have an unsupported type.
    422  — all resumes failed to process.
    503  — SBERT model unavailable.
    500  — unexpected server error.
    """
    _check_model_available()

    # Validate batch size bounds
    if not resumes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No resume files were uploaded.",
        )
    if len(resumes) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Batch size {len(resumes)} exceeds the maximum of "
                f"{MAX_BATCH_SIZE} resumes per request."
            ),
        )

    # Validate all files upfront — fail fast before writing anything to disk
    for file in resumes:
        _validate_resume_file(file)

    # Pre-process job description once — shared across all resumes.
    # The embedding is computed here ONCE and passed into each per-resume
    # pipeline call, eliminating N redundant SBERT inference calls.
    cleaned_jd: str      = preprocess_text(job_description)
    jd_skills: list[str] = extract_skills(cleaned_jd, _skills_list)
    jd_embedding         = generate_embedding(cleaned_jd, _model)
    logger.info(
        "Batch analysis started: %d resumes | JD skills: %d | JD embedding dim: %d.",
        len(resumes), len(jd_skills), len(jd_embedding),
    )

    tmp_paths: list[str]         = []
    filenames: list[str]         = []
    pipeline_results: list[dict] = []
    failed: list[dict]           = []

    try:
        # ── Phase A: Persist all uploads to temp files ────────────────────
        for file in resumes:
            contents = await _read_and_validate_content(file)
            suffix   = Path(file.filename).suffix.lower()
            tmp_path = _write_temp_file(contents, suffix)
            tmp_paths.append(tmp_path)
            filenames.append(file.filename)

        # ── Phase B: Run the pipeline for each resume individually ────────
        for idx, (tmp_path, filename) in enumerate(zip(tmp_paths, filenames)):
            logger.info(
                "Processing resume %d/%d: '%s'.", idx + 1, len(resumes), filename
            )
            try:
                result = _run_pipeline_for_resume(tmp_path, cleaned_jd, jd_skills, jd_embedding)
                result["filename"] = filename
                pipeline_results.append(result)
            except HTTPException as exc:
                # Log and continue — one bad resume should not abort the batch
                logger.warning(
                    "Pipeline failed for '%s': [HTTP %d] %s",
                    filename, exc.status_code, exc.detail,
                )
                failed.append({"filename": filename, "error": exc.detail})

        # Require at least one successful result
        if not pipeline_results:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "All uploaded resumes failed to process. "
                    f"Errors: {failed}"
                ),
            )

        # ── Phase C: Rank candidates by similarity score ──────────────────
        candidate_names: list[str]   = [r["filename"]         for r in pipeline_results]
        similarity_scores: list[float] = [r["similarity_score"] for r in pipeline_results]

        ranked: list[dict] = rank_candidates(candidate_names, similarity_scores)

        # ── Phase D: Enrich ranked list with per-resume pipeline details ──
        # Build O(1) lookup from filename → pipeline result
        results_index: dict[str, dict] = {
            r["filename"]: r for r in pipeline_results
        }

        ranked_candidates: list[dict] = []
        for entry in ranked:
            fname  = entry["candidate_name"]
            detail = results_index[fname]
            ranked_candidates.append({
                "rank":             entry["rank"],
                "filename":         fname,
                "similarity_score": entry["similarity_score"],
                "resume_skills":    detail["resume_skills"],
                "matched_skills":   detail["matched_skills"],
                "missing_skills":   detail["missing_skills"],
            })

        # ── Build final response payload ──────────────────────────────────
        response_payload: dict = {
            "total_resumes":     len(resumes),
            "processed":         len(pipeline_results),
            "failed":            len(failed),
            "job_skills":        jd_skills,
            "ranked_candidates": ranked_candidates,
        }
        if failed:
            response_payload["failed_files"] = failed

        top = ranked_candidates[0] if ranked_candidates else {}
        logger.info(
            "Batch complete — %d processed, %d failed. "
            "Top candidate: '%s' (score: %.4f).",
            len(pipeline_results),
            len(failed),
            top.get("filename", "n/a"),
            top.get("similarity_score", 0.0),
        )
        return JSONResponse(content=response_payload, status_code=status.HTTP_200_OK)

    except HTTPException:
        raise   # pass through known HTTP errors unchanged

    except Exception as exc:
        logger.exception("Unhandled error in /analyze-batch: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred. Please try again.",
        ) from exc

    finally:
        # Always clean up every temp file regardless of outcome
        for path in tmp_paths:
            _safe_delete(path)
