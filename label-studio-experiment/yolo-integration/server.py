import os
import sys
import logging
from typing import Dict, Any, Optional
from contextlib import asynccontextmanager
import argparse
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# Ensure current directory is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from model import YOLO11Model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s"
)
logger = logging.getLogger("yolo11-fastapi-backend")

# Global model instance
model: Optional[YOLO11Model] = None


def init_model():
    """Helper to initialize the model if not already loaded."""
    global model
    if model is None:
        logger.info("Initializing YOLO11n model...")
        model = YOLO11Model(
            model_path=os.path.join(CURRENT_DIR, "yolo11n.pt"),
            score_threshold=0.25
        )
        logger.info("YOLO11n model initialized successfully.")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    init_model()
    yield
    logger.info("Shutting down YOLO11 FastAPI Backend.")


# Initialize FastAPI application
app = FastAPI(
    title="Label Studio YOLO11 ML Backend",
    description="FastAPI Machine Learning Backend for Label Studio using Ultralytics YOLO11n",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
@app.get("/health")
def health() -> Dict[str, Any]:
    """
    Health check endpoint queried by Label Studio to verify backend status.
    """
    return {
        "status": "UP",
        "model_dir": CURRENT_DIR,
        "v2": False
    }


@app.post("/setup")
def setup(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Setup endpoint invoked by Label Studio when connecting the ML backend.
    Receives project configuration (XML schema) and registers class labels.
    """
    global model
    if model is None:
        init_model()

    logger.info(f"Received /setup request: {data}")

    schema = data.get("schema") or data.get("label_config")
    if schema:
        model.label_config = schema
        model._parse_label_config()

    return {"model_version": model.model_version}


@app.post("/predict")
def predict(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Inference endpoint invoked by Label Studio to obtain pre-annotations.
    Accepts task dictionaries, runs YOLO11n prediction, converts bounding boxes
    to percentage coordinates, and maps classes to project labels.
    """
    global model
    if model is None:
        init_model()

    tasks = data.get("tasks", [])
    logger.info(f"Received /predict request for {len(tasks)} task(s)")

    # Update label config if provided in predict request
    schema = data.get("label_config")
    if schema and not model.label_config:
        model.label_config = schema
        model._parse_label_config()

    # Generate predictions using YOLO11Model
    predictions = model.predict(tasks)

    return {
        "results": predictions,
        "model_version": model.model_version
    }


@app.post("/webhook")
def webhook(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Webhook endpoint for Label Studio project events.
    Training is disabled per requirements (pretrained inference only).
    """
    event = data.get("action", "unknown")
    logger.info(f"Received webhook event '{event}'. Retraining is skipped (inference only).")
    return {"status": "ok", "event": event}


@app.get("/is_training")
def is_training() -> Dict[str, Any]:
    """Status endpoint reporting whether training is underway."""
    return {"is_training": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label Studio YOLO11 FastAPI Backend")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface (default: 0.0.0.0)")
    parser.add_argument("-p", "--port", type=int, default=9090, help="Port to bind (default: 9090)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--label-studio-url", type=str, default="http://localhost:8081",
                        help="Label Studio URL for downloading uploaded images (default: http://localhost:8081)")
    parser.add_argument("--api-key", type=str, default="",
                        help="Label Studio API key for authenticated image downloads")

    args = parser.parse_args()

    # Set env vars so model.py can download images from Label Studio
    os.environ["LABEL_STUDIO_URL"] = args.label_studio_url
    if args.api_key:
        os.environ["LABEL_STUDIO_API_KEY"] = args.api_key

    print(f"\n========================================================")
    print(f" Starting YOLO11 FastAPI Backend on http://{args.host}:{args.port}")
    print(f" Ready to connect with Label Studio ({args.label_studio_url})")
    print(f"========================================================\n")

    uvicorn.run("server:app", host=args.host, port=args.port, reload=args.reload)
