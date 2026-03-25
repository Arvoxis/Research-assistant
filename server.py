"""
server.py — FastAPI web server for the Antigravity Research Intelligence Engine.

Serves the frontend static files and provides an SSE endpoint
that streams pipeline progress and results in real-time.

Usage:
    python server.py
    → Opens http://localhost:8000
"""

import json
import asyncio
import logging

from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from starlette.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("antigravity.server")

app = FastAPI(title="Antigravity Research Engine", version="1.0.0")

# CORS for dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
async def serve_index():
    """Serve the main frontend page."""
    return FileResponse("frontend/index.html")


async def _sse_generator(query: str, no_cache: bool):
    """Run the pipeline in a thread and yield SSE events."""
    from modules.pipeline import run_pipeline

    loop = asyncio.get_event_loop()

    # Collect events from the synchronous generator in a thread
    def _run():
        return list(run_pipeline(query, use_cache=not no_cache))

    try:
        events = await loop.run_in_executor(None, _run)
        for event in events:
            data = json.dumps(event, default=str)
            yield f"data: {data}\n\n"
            await asyncio.sleep(0.01)  # small delay for smooth streaming
    except Exception as e:
        logger.exception("Pipeline error: %s", e)
        error_event = json.dumps({
            "stage": "error",
            "progress": 1.0,
            "message": f"Pipeline error: {str(e)}",
            "data": {"error": True},
        })
        yield f"data: {error_event}\n\n"


@app.get("/api/search")
async def search(
    q: str = Query(..., min_length=1, description="Research query"),
    no_cache: bool = Query(False, description="Skip cache"),
):
    """SSE endpoint — streams pipeline progress events as JSON."""
    return StreamingResponse(
        _sse_generator(q, no_cache),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    print("\n  🚀 Antigravity Research Engine")
    print("  ─────────────────────────────")
    print("  Open http://localhost:8000 in your browser\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
