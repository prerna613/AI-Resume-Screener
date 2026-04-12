from fastapi import FastAPI
from backend.api.routes import router

app = FastAPI(
    title="AI Resume Intelligence System",
    version="0.1.1"
)

app.include_router(router, prefix="/api/v1")