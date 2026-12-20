"""FastAPI application entrypoint serving both REST API (/api/v1) and VeritasIQ Web UI (/)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from src.api.routes import router as api_router
from src.api.state import VeritasEngine
from src.config import PROJECT_ROOT, Settings, get_settings
from src.logging_config import setup_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    app = FastAPI(
        title="VeritasIQ — Hybrid RAG + Text-to-SQL Intelligence Engine",
        description="Production-grade Hybrid RAG + Read-Only Text-to-SQL API with Automated Evaluation.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.engine = VeritasEngine(cfg)
    app.include_router(api_router)

    frontend_html = PROJECT_ROOT / "frontend" / "index.html"

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        if frontend_html.exists():
            return FileResponse(frontend_html)
        return JSONResponse({"message": "VeritasIQ API is running. Visit /docs for Swagger UI."})

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run("src.api.main:app", host=cfg.api_host, port=cfg.api_port, reload=True)
