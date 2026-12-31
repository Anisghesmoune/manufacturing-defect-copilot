"""FastAPI application for Manufacturing Defect Copilot (Inspectra)."""

from pathlib import Path
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from core.config import load_config
from core.pipeline import ManufacturingCopilotPipeline
from core.schemas import NLPOutput, PipelineResponse, RAGOutput, VisionOutput
from modules.nlp.predictor import build_nlp_predictor
from modules.rag.retriever import build_rag_retriever
from modules.vision.predictor import build_vision_predictor

config = load_config()
app = FastAPI(
    title=config["project"]["name"],
    version=config["project"]["version"],
)
pipeline = ManufacturingCopilotPipeline(
    vision=build_vision_predictor(config),
    nlp=build_nlp_predictor(config),
    rag=build_rag_retriever(config),
)


class NLPPredictRequest(BaseModel):
    ticket_text: str


class RAGRetrieveRequest(BaseModel):
    query: str
    top_k: int = 4


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "mvp_domain": config["project"]["mvp_domain"],
        "vision_backend": type(pipeline.vision).__name__,
        "nlp_backend": type(pipeline.nlp).__name__,
        "rag_backend": type(pipeline.rag).__name__,
    }


@app.post("/nlp/predict", response_model=NLPOutput)
async def predict_nlp(payload: NLPPredictRequest) -> NLPOutput:
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=400, detail="ticket_text ne peut pas être vide.")
    return pipeline.nlp.predict(payload.ticket_text)


@app.post("/rag/retrieve", response_model=RAGOutput)
async def retrieve_rag(payload: RAGRetrieveRequest) -> RAGOutput:
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="query ne peut pas être vide.")
    top_k = max(1, min(int(payload.top_k), 10))
    return pipeline.rag.retrieve(payload.query, top_k=top_k)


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

