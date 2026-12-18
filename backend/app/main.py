"""
TerraSpectra FastAPI Application Entrypoint.
Provides RESTful APIs for exploratory hyperspectral analytics.
"""

import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import (
    API_VERSION,
    APP_NAME,
    FIGURES_DIR
)
from backend.app.api import (
    health,
    datasets,
    spectral,
    roi,
    reports,
    pca,
    clustering,
    ingestion,
    models,
    uploads,
    inference,
    geospatial,
    spatial_demo,
    temporal_demo,
)
from backend.app.services.upload_service import MAX_UPLOAD_BYTES
from backend.app.api.experimental import (
    router as experimental_router,
)


class RequestBodyLimitMiddleware:
    """Reject oversized requests before multipart parsing buffers uploads."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path == "/api/uploads":
            request_limit = self.max_bytes
        elif path.startswith("/api/geospatial/"):
            request_limit = min(self.max_bytes, 8 * 1024 * 1024)
        else:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = request_limit + 1
            if declared_size > request_limit:
                await self._send_too_large(send, request_limit)
                return

        received = 0
        oversized = False
        response_messages = []

        async def limited_receive():
            nonlocal received, oversized
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > request_limit:
                    oversized = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def buffered_send(message):
            response_messages.append(message)

        await self.app(scope, limited_receive, buffered_send)
        if oversized:
            await self._send_too_large(send, request_limit)
            return
        for message in response_messages:
            await send(message)

    async def _send_too_large(self, send, request_limit: int):
        body = json.dumps(
            {
                "detail": {
                    "error": "request_too_large",
                    "message": f"Maximum request body is {request_limit} bytes.",
                }
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

app = FastAPI(
    title=APP_NAME,
    version=API_VERSION,
    description=(
        "Exploratory Hyperspectral Analytics Platform for agricultural disease research. "
        "Provides REST endpoints for cube inspection, spectral profiling, ROI contrast, "
        "and data quality verification."
    ),
    docs_url="/docs",
    redoc_url="/redoc"
)
app.add_middleware(RequestBodyLimitMiddleware, max_bytes=MAX_UPLOAD_BYTES)

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000"
]

# CORS middleware for explicit local development origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static figures directory for figure retrieval
if FIGURES_DIR.exists():
    app.mount("/static/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

# Register API routers with /api prefix
app.include_router(health.router, prefix="/api")
app.include_router(datasets.router, prefix="/api")
app.include_router(spectral.router, prefix="/api")
app.include_router(roi.router, prefix="/api")
app.include_router(reports.router, prefix="/api")
app.include_router(pca.router, prefix="/api")
app.include_router(clustering.router, prefix="/api")
app.include_router(ingestion.router, prefix="/api")
app.include_router(models.router, prefix="/api")
app.include_router(uploads.router, prefix="/api")
app.include_router(inference.router, prefix="/api")
app.include_router(geospatial.router, prefix="/api")
app.include_router(spatial_demo.router, prefix="/api")
app.include_router(temporal_demo.router, prefix="/api")
app.include_router(
    experimental_router,
    prefix="/api",
)


@app.get("/")
def root():
    """Root endpoint returning platform information."""
    return {
        "message": "Welcome to TerraSpectra Hyperspectral Analytics API",
        "version": API_VERSION,
        "docs_url": "/docs",
        "health_url": "/api/health",
        "datasets_url": "/api/datasets"
    }
