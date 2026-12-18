"""FastAPI application entrypoint for the AI Customer Support Agent."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import SessionLocal, init_db
from app.observability.logging import configure_logging
from app.observability.middleware import ObservabilityMiddleware
from app.routers import agent, chat, evaluation, knowledge, observability, orders, tickets
from app.schemas import HealthResponse
from app.seed import seed_database


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Configure structured logging, initialize SQLite tables, and seed sample data."""
    configure_logging(get_settings().log_level)
    init_db()
    with SessionLocal() as db:
        seed_database(db)
    yield


app = FastAPI(
    title="AI Customer Support Agent API",
    description=(
        "Phase 1 backend for the AI Customer Support Agent — "
        "mock e-commerce APIs, conversation history, and Gemini-powered support."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(ObservabilityMiddleware)


@app.get("/", tags=["System"])
def root() -> dict[str, str]:
    """Basic welcome endpoint with quick links."""
    return {
        "service": "AI Customer Support Agent API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health and configuration status."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_env=settings.app_env,
        gemini_model=settings.gemini_model,
        gemini_configured=settings.is_gemini_configured,
    )


app.include_router(agent.router)
app.include_router(chat.router)
app.include_router(evaluation.router)
app.include_router(knowledge.router)
app.include_router(observability.router)
app.include_router(orders.router)
app.include_router(tickets.router)
