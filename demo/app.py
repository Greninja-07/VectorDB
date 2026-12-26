"""Local, single-worker FastAPI application."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import subprocess
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .documents import MAX_BYTES
from .model import load_model
from .store import ROOT, Store


class Query(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    k: int = Field(default=5, ge=1, le=20)


def create_app(directory, model=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Store(directory, model or load_model())
        try:
            yield
        finally:
            app.state.store.close()

    app = FastAPI(title="Folio · VectorDB", lifespan=lifespan)

    @app.exception_handler(subprocess.CalledProcessError)
    async def engine_failure(request: Request, exc):
        logging.error("VectorDB failed: %s", exc.stderr.decode(errors="replace"))
        return JSONResponse({"detail": "Index operation failed. Check the server log."}, status_code=503)

    @app.get("/api/stats")
    def stats():
        return app.state.store.stats()

    @app.post("/api/import")
    def upload(files: list[UploadFile]):
        if len(files) > 20:
            raise HTTPException(413, "Import up to 20 files at once")
        batch = []
        for file in files:
            name = Path((file.filename or "").replace("\\", "/")).name
            batch.append((name, file.file.read(MAX_BYTES + 1)))
        return {"files": app.state.store.ingest(batch)}

    @app.post("/api/samples")
    def samples():
        files = [(p.name, p.read_bytes()) for p in sorted((ROOT / "samples").iterdir())
                 if p.is_file() and p.suffix in {".txt", ".md", ".pdf"}]
        return {"files": app.state.store.ingest(files)}

    @app.post("/api/search")
    def search(request: Query):
        return app.state.store.search(request.query, request.k)

    @app.get("/api/documents/{document}/pages/{page}")
    def source(document: int, page: int):
        text = app.state.store.page(document, page)
        if text is None:
            raise HTTPException(404, "Page not found")
        return {"text": text}

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True, check_dir=False), name="web")
    return app


app = create_app(os.environ.get("VECTORDB_DEMO_DIR", ROOT / "store"))
