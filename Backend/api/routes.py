import os
import logging
import tempfile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from backend.modules.resume_parser import extract_text
from backend.modules.preprocessing import preprocess_text
from backend.modules.skill_extractor import load_skills, extract_skills
from backend.modules.embedding import generate_embedding
from backend.modules.similarity import compute_similarity
from backend.modules.skill_gap import analyze_skill_gap
from backend.modules.ranking import rank_candidates
from backend.models.sbert_model import load_sbert_model

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
router = APIRouter()

logger = logging.getLogger(__name__)

router = APIRouter()

SKILLS_CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "skills.csv"
)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_MB = 10

# -------------------------------------------------------------------
# Load resources at startup
# -------------------------------------------------------------------

try:
    _skills_list = load_skills(SKILLS_CSV_PATH)
    logger.info("Loaded %d skills.", len(_skills_list))
except Exception as e:
    logger.warning("Skills CSV failed to load: %s", e)
    _skills_list = []

try:
    _sbert_model = load_sbert_model()
    logger.info("SBERT model ready.")
except Exception as e:
    logger.error("SBERT failed to load: %s", e)
    _sbert_model = None

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _validate_file(file: UploadFile):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file has no filename"
        )

    ext = os.path.splitext(file.filename)[-1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Only PDF or DOCX resumes are allowed"
        )


async def _save_upload(file: UploadFile):

    ext = os.path.splitext(file.filename)[-1].lower()

    data = await file.read()

    if len(data) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File exceeds 10MB limit"
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(data)
        return tmp.name

# -------------------------------------------------------------------
# SINGLE RESUME ANALYSIS
# -------------------------------------------------------------------

@router.post("/analyze")
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(..., min_length=10)
):

    if _sbert_model is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding model unavailable"
        )

    _validate_file(resume)

    tmp_path = await _save_upload(resume)

    try:

        raw_text = extract_text(tmp_path)

        cleaned_resume = preprocess_text(raw_text)
        cleaned_jd = preprocess_text(job_description)

        resume_skills = extract_skills(cleaned_resume, _skills_list)
        job_skills = extract_skills(cleaned_jd, _skills_list)

        resume_vec = generate_embedding(cleaned_resume, _sbert_model)
        jd_vec = generate_embedding(cleaned_jd, _sbert_model)

        score = compute_similarity(resume_vec, jd_vec)

        gap = analyze_skill_gap(
            job_skills if job_skills else ["n/a"],
            resume_skills
        )

        return {
            "similarity_score": round(score, 4),
            "resume_skills": resume_skills,
            "job_skills": job_skills,
            "matched_skills": gap["matched_skills"],
            "missing_skills": gap["missing_skills"]
        }

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# -------------------------------------------------------------------
# MULTIPLE RESUME RANKING
# -------------------------------------------------------------------

@router.post("/analyze-batch")
async def analyze_batch(
    resumes: list[UploadFile] = File(...),
    job_description: str = Form(..., min_length=10)
):

    if _sbert_model is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding model unavailable"
        )

    cleaned_jd = preprocess_text(job_description)
    jd_vec = generate_embedding(cleaned_jd, _sbert_model)

    results = []

    for resume in resumes:

        _validate_file(resume)

        tmp_path = await _save_upload(resume)

        try:

            raw_text = extract_text(tmp_path)

            cleaned_resume = preprocess_text(raw_text)

            resume_vec = generate_embedding(cleaned_resume, _sbert_model)

            score = compute_similarity(resume_vec, jd_vec)

            results.append({
                "candidate_name": resume.filename,
                "similarity_score": score
            })

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    names = [r["candidate_name"] for r in results]
    scores = [r["similarity_score"] for r in results]

    ranked = rank_candidates(names, scores)

    return JSONResponse({
        "total_candidates": len(resumes),
        "ranked_candidates": ranked
    })