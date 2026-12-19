"""FastAPI application for Manufacturing Defect Copilot (Inspectra)."""

from pathlib import Path
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from core.config import load_config
from core.pipeline import ManufacturingCopilotPipeline
from core.schemas import PipelineResponse, VisionOutput
from modules.vision.predictor import build_vision_predictor

config = load_config()
app = FastAPI(
    title=config["project"]["name"],
    version=config["project"]["version"],
)
pipeline = ManufacturingCopilotPipeline(vision=build_vision_predictor(config))


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "mvp_domain": config["project"]["mvp_domain"],
        "vision_backend": type(pipeline.vision).__name__,
    }


@app.post("/vision/predict", response_model=VisionOutput)
async def predict_vision(image: UploadFile = File(...)) -> VisionOutput:
    suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await image.read())
        tmp_path = Path(tmp.name)
    try:
        return pipeline.vision.predict(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/analyze", response_model=PipelineResponse)
async def analyze(
    image: Optional[UploadFile] = File(default=None),
    ticket_text: Optional[str] = Form(default=None),
) -> PipelineResponse:
    if image is None and not ticket_text:
        raise HTTPException(status_code=400, detail="Fournir au moins une image ou un ticket_text.")

    tmp_path: Optional[Path] = None
    if image is not None:
        suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await image.read())
            tmp_path = Path(tmp.name)

    try:
        return pipeline.run(image_path=tmp_path, ticket_text=ticket_text)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

