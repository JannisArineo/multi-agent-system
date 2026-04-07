import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from config.settings import get_settings
from models.schemas import (
    AgentStatusUpdate,
    UserRequest,
    WebSocketMessage,
)
from services.orchestrator import Orchestrator
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

orchestrator: Orchestrator


@asynccontextmanager
async def lifespan(app: FastAPI):
    global orchestrator
    logger.info("Starting Multi-Agent System...")
    orchestrator = Orchestrator()
    logger.info("System ready.")
    yield
    logger.info("Shutting down Multi-Agent System.")


app = FastAPI(
    title="Multi-Agent System",
    description="A multi-agent AI system with Supervisor, Research and Execution agents.",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Static files
# ---------------------------------------------------------------------------

static_path = Path(__file__).parent / "frontend" / "static"
app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main UI."""
    html_file = Path(__file__).parent / "frontend" / "index.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.openai_model}


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    logger.info("WebSocket connected | session_id=%s", session_id)

    try:
        while True:
            raw = await websocket.receive_text()

            # Parse incoming message
            try:
                data = json.loads(raw)
                request = UserRequest(**data)
            except (json.JSONDecodeError, ValidationError) as exc:
                await _send(websocket, "error", {"message": f"Invalid request: {exc}"})
                continue

            # Status callback — pushed to the client in real time
            async def push_status(update: AgentStatusUpdate):
                await _send(
                    websocket,
                    "status_update",
                    {
                        "agent_role": update.agent_role.value,
                        "agent_name": update.agent_name,
                        "status": update.status.value,
                        "message": update.message,
                    },
                )

            # Process the request
            try:
                response = await orchestrator.handle_request(
                    user_message=request.message,
                    session_id=session_id,
                    status_callback=push_status,
                )
                await _send(
                    websocket,
                    "final_response",
                    {
                        "session_id": response.session_id,
                        "answer": response.final_answer,
                        "timestamp": response.timestamp.isoformat(),
                    },
                )
            except Exception as exc:
                logger.error(
                    "Unhandled error in session_id=%s: %s", session_id, exc
                )
                await _send(
                    websocket,
                    "error",
                    {"message": "An unexpected error occurred. Please try again."},
                )

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected | session_id=%s", session_id)


async def _send(websocket: WebSocket, msg_type: str, payload: dict) -> None:
    msg = WebSocketMessage(type=msg_type, payload=payload)
    await websocket.send_text(msg.model_dump_json())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_debug,
        log_level=settings.log_level.lower(),
    )
