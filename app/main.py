import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS
from app.schemas import HealthResponse
from app.services.ml_service import ml_service
from app.services.history_service import history_service
from app.routers import predict, xray

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("spine_health.main")

# Load at import time too: serverless runtimes (e.g. Vercel) may not run lifespan events.
try:
    ml_service.load_model()
    history_service.init_db()
except Exception as e:
    logger.error(f"Import-time initialization failed: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load ML model into memory once and ensure SQLite schema exists
    logger.info("Initializing Spine Health Analyzer API...")
    try:
        ml_service.load_model()
        history_service.init_db()
    except Exception as e:
        logger.error(f"Startup initialization failed: {e}")
    yield
    # Shutdown
    logger.info("Shutting down Spine Health Analyzer API...")

app = FastAPI(
    title="Spine Health Biomechanical Analyzer API",
    description="High-performance, stateless REST API for spinal health classification and X-Ray processing.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration: wildcard origins must disable allow_credentials per Fetch/CORS spec
allow_all_origins = "*" in CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=not allow_all_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount feature routers
app.include_router(predict.router)
app.include_router(xray.router)

@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Health check endpoint indicating API operational status and model readiness."""
    return HealthResponse(
        status="ok",
        model_loaded=ml_service.is_loaded,
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
