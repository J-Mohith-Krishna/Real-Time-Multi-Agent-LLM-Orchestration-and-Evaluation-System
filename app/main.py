from fastapi import FastAPI

from app.api.routes import router
from app.core.logging import configure_logging


configure_logging()

app = FastAPI(
    title="Multi-Agent Orchestration and Evaluation System",
    version="0.1.0",
    description="Dynamic orchestrator-mediated multi-agent system.",
)
app.include_router(router)

