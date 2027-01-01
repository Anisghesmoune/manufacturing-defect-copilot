"""API et page de démonstration de Manufacturing Defect Copilot (Inspectra)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
import hashlib
import io
import json
import logging
from pathlib import Path
import tempfile
import threading
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from core.config import PROJECT_ROOT, load_config
from core.factory import build_pipeline, simulated_allowed
from core.pipeline import ManufacturingCopilotPipeline
from core.review_store import AlreadyDecided, ReviewStore, UnknownAnalysis
from core.schemas import BrickStatus, FinalReport, NLPOutput, PipelineResponse, RAGOutput, VisionOutput
from modules.llm.generator import LLMUnavailable, OllamaReportGenerator
from modules.vision.predictor import UnknownBoardError

logger = logging.getLogger(__name__)

config = load_config()
UI_DIR = PROJECT_ROOT / "ui"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
LANGUAGE = config["llm"].get("report_language", "fr")
IMAGE_SUFFIXES = {"JPEG": ".jpg", "PNG": ".png", "BMP": ".bmp", "WEBP": ".webp"}


def _tr(french: str, english: str) -> str:
    return english if LANGUAGE == "en" else french


def _reviews_path() -> Path:
    """Un historique par langue : l'écran anglais ne montre pas les analyses faites en français."""
    path = PROJECT_ROOT / config["runtime"]["reviews_db"]
    return path.with_stem(f"{path.stem}_en") if LANGUAGE == "en" else path


def _warm_up(llm: OllamaReportGenerator) -> None:
    try:
        llm.warm_up()
        logger.info("Modèle de rédaction chargé.")
    except LLMUnavailable as exc:
        logger.warning("%s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.pipeline = build_pipeline(config)
    app.state.store = ReviewStore(_reviews_path())
    app.state.warm_up = None
    if isinstance(app.state.pipeline.llm, OllamaReportGenerator):
        app.state.warm_up = threading.Thread(target=_warm_up, args=(app.state.pipeline.llm,), daemon=True)
        app.state.warm_up.start()
    yield


app = FastAPI(title=config["project"]["name"], version=config["project"]["version"], lifespan=lifespan)


def _llm_state(request: Request) -> Literal["ready", "loading", "absent"]:
    llm = request.app.state.pipeline.llm
    if not isinstance(llm, OllamaReportGenerator):
        return "absent"
    warming: Optional[threading.Thread] = request.app.state.warm_up
    # Testé en premier : Ollama peut déjà lister un modèle dont le chargement n'est pas fini.
    if warming is not None and warming.is_alive():
        return "loading"
    try:
        return "ready" if llm.is_loaded() else "absent"
    except LLMUnavailable:
        return "absent"


def _board_refusal(exc: UnknownBoardError) -> str:
    return _tr(
        str(exc),
        "Whole board of an unknown model: add the photo of a healthy board of this model, "
        "or drop a close-up of the suspect zone.",
    )


@app.exception_handler(UnknownBoardError)
def unknown_board(request: Request, exc: UnknownBoardError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _board_refusal(exc)})


def get_pipeline(request: Request) -> ManufacturingCopilotPipeline:
    return request.app.state.pipeline


def get_store(request: Request) -> ReviewStore:
    return request.app.state.store


class NLPPredictRequest(BaseModel):
    ticket_text: str


class RAGRetrieveRequest(BaseModel):
    query: str
    top_k: int = 4


class AnalysisResponse(PipelineResponse):
    analysis_id: str


class ReviewRequest(BaseModel):
    decision: Literal["validated", "corrected", "rejected"]
    reviewer: str = Field(min_length=1, max_length=80)
    comment: str = Field(default="", max_length=1000)
    report: Optional[FinalReport] = None


class HealthResponse(BaseModel):
    status: str
    mvp_domain: str
    vision_backend: str
    nlp_backend: str
    rag_backend: str
    simulated_allowed: bool
    llm_state: Literal["ready", "loading", "absent"]
    bricks: list[BrickStatus]


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    pipeline = get_pipeline(request)
    return HealthResponse(
        status="ok",
        mvp_domain=config["project"]["mvp_domain"],
        vision_backend=type(pipeline.vision).__name__,
        nlp_backend=type(pipeline.nlp).__name__,
        rag_backend=type(pipeline.rag).__name__,
        simulated_allowed=simulated_allowed(config),
        llm_state=_llm_state(request),
        bricks=pipeline.brick_status(),
    )


def _read_image(image: UploadFile) -> tuple[bytes, str]:
    """Contrôle la taille et le vrai format du fichier ; retourne son contenu et son extension."""
    max_mb = int(config["runtime"]["max_image_mb"])
    data = image.file.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=_tr(f"Image trop lourde : {max_mb} Mo au maximum.", f"Image too large: {max_mb} MB at most."))
    try:
        with Image.open(io.BytesIO(data)) as opened:
            image_format = opened.format or ""
            opened.verify()
    except Exception as exc:  # Pillow lève des types variés selon le format
        raise HTTPException(status_code=415, detail=_tr("Ce fichier n'est pas une image lisible.", "This file is not a readable image.")) from exc
    if image_format not in IMAGE_SUFFIXES:
        raise HTTPException(status_code=415, detail=_tr("Formats acceptés : JPEG, PNG, BMP, WebP.", "Accepted formats: JPEG, PNG, BMP, WebP."))
    return data, IMAGE_SUFFIXES[image_format]


class _Upload:
    """Entrées contrôlées, avec une copie temporaire de l'image qui garde son nom d'origine."""

    def __init__(self, image: Optional[UploadFile], ticket_text: Optional[str]) -> None:
        self.ticket = (ticket_text or "").strip() or None
        max_chars = int(config["runtime"]["max_ticket_chars"])
        if self.ticket and len(self.ticket) > max_chars:
            raise HTTPException(status_code=413, detail=_tr(f"Ticket trop long : {max_chars} caractères au maximum.", f"Ticket too long: {max_chars} characters at most."))
        has_image = image is not None and bool(image.filename)
        if not has_image and self.ticket is None:
            raise HTTPException(status_code=400, detail=_tr("Fournir au moins une image ou un ticket.", "Provide at least an image or a ticket."))
        self.name: Optional[str] = None
        self.sha256: Optional[str] = None
        self.path: Optional[Path] = None
        self._dir: Optional[tempfile.TemporaryDirectory[str]] = None
        if has_image:
            data, suffix = _read_image(image)
            self.name = Path(image.filename.replace("\\", "/")).name[:120]
            self.sha256 = hashlib.sha256(data).hexdigest()
            self._dir = tempfile.TemporaryDirectory(prefix="inspectra_")
            safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(self.name).stem)[:80]
            self.path = Path(self._dir.name) / f"{safe_stem or 'image'}{suffix}"
            self.path.write_bytes(data)

    def close(self) -> None:
        if self._dir is not None:
            self._dir.cleanup()


def _dump(value: BaseModel) -> dict[str, Any]:
    return value.model_dump(mode="json", by_alias=True)


def _save(store: ReviewStore, upload: _Upload, response: PipelineResponse) -> AnalysisResponse:
    analysis_id = store.add(response, upload.name, upload.sha256, upload.ticket)
    return AnalysisResponse(analysis_id=analysis_id, **dict(response))


@app.post("/nlp/predict", response_model=NLPOutput)
def predict_nlp(payload: NLPPredictRequest, request: Request) -> NLPOutput:
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=400, detail=_tr("ticket_text ne peut pas être vide.", "ticket_text cannot be empty."))
    return get_pipeline(request).nlp.predict(payload.ticket_text)


@app.post("/rag/retrieve", response_model=RAGOutput)
def retrieve_rag(payload: RAGRetrieveRequest, request: Request) -> RAGOutput:
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail=_tr("query ne peut pas être vide.", "query cannot be empty."))
    top_k = max(1, min(int(payload.top_k), 10))
    found = get_pipeline(request).rag.retrieve(payload.query, top_k=top_k)
    # Le rapport reçoit toujours une procédure entière et sa sécurité ; ici, l'appelant fixe le nombre d'étapes.
    return found.model_copy(update={"chunks": found.chunks[:top_k]})


@app.post("/vision/predict", response_model=VisionOutput)
def predict_vision(request: Request, image: UploadFile = File(...)) -> VisionOutput:
    upload = _Upload(image, None)
    try:
        return get_pipeline(request).vision.predict(upload.path).model_copy(update={"image_id": upload.name})
    finally:
        upload.close()


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(
    request: Request,
    image: Optional[UploadFile] = File(default=None),
    ticket_text: Optional[str] = Form(default=None),
) -> AnalysisResponse:
    upload = _Upload(image, ticket_text)
    try:
        response = get_pipeline(request).run(upload.path, upload.ticket, upload.name)
    finally:
        upload.close()
    return _save(get_store(request), upload, response)


@app.post("/analyze/stream")
def analyze_stream(
    request: Request,
    image: Optional[UploadFile] = File(default=None),
    ticket_text: Optional[str] = Form(default=None),
) -> StreamingResponse:
    """Une ligne JSON par brique terminée : `{"step": ..., "data": ...}`, puis `done` ou `error`."""
    upload = _Upload(image, ticket_text)
    pipeline, store = get_pipeline(request), get_store(request)

    def events() -> Iterator[str]:
        try:
            for step, value in pipeline.run_steps(upload.path, upload.ticket, upload.name):
                payload = _save(store, upload, value) if step == "done" else value
                yield json.dumps({"step": step, "data": _dump(payload)}, ensure_ascii=False) + "\n"
        except UnknownBoardError as exc:
            yield json.dumps({"step": "error", "data": {"detail": _board_refusal(exc)}}, ensure_ascii=False) + "\n"
        except Exception:
            logger.exception("Analyse interrompue")
            yield json.dumps({"step": "error", "data": {"detail": _tr("Analyse interrompue. Voir le terminal.", "Analysis interrupted. See the terminal.")}}) + "\n"
        finally:
            upload.close()

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/analyses")
def list_analyses(request: Request) -> list[dict[str, Any]]:
    return get_store(request).recent()


@app.get("/analyses/{analysis_id}")
def read_analysis(analysis_id: str, request: Request) -> dict[str, Any]:
    try:
        return get_store(request).get(analysis_id)
    except UnknownAnalysis as exc:
        raise HTTPException(status_code=404, detail=_tr("Analyse introuvable.", "Analysis not found.")) from exc


@app.post("/analyses/{analysis_id}/review")
def review_analysis(analysis_id: str, payload: ReviewRequest, request: Request) -> dict[str, Any]:
    reviewer = payload.reviewer.strip()
    if not reviewer:
        raise HTTPException(status_code=422, detail=_tr("Indiquer le nom de la personne qui décide.", "Enter the name of the person who decides."))
    if payload.decision == "corrected" and payload.report is None:
        raise HTTPException(status_code=422, detail=_tr("Une correction doit contenir le rapport corrigé.", "A correction must contain the corrected report."))
    try:
        return get_store(request).decide(
            analysis_id, payload.decision, reviewer, payload.comment.strip(), payload.report
        )
    except UnknownAnalysis as exc:
        raise HTTPException(status_code=404, detail=_tr("Analyse introuvable.", "Analysis not found.")) from exc
    except AlreadyDecided as exc:
        raise HTTPException(status_code=409, detail=_tr("Une décision existe déjà pour cette analyse.", "A decision already exists for this analysis.")) from exc


@app.get("/samples")
def list_samples() -> list[dict[str, str]]:
    """Cas prêts à l'emploi : les vraies images de `reel/` si elles sont là, sinon les images dessinées."""
    index = SAMPLES_DIR / "reel" / "samples.json"
    if not index.exists():
        index = SAMPLES_DIR / "samples.json"
    if not index.exists():
        return []
    return [
        {
            "image": s["image"],
            "label": s.get(f"label_{LANGUAGE}", s["label"]),
            "ticket": s.get(f"ticket_{LANGUAGE}", s["ticket"]),
        }
        for s in json.loads(index.read_text(encoding="utf-8"))
        if (SAMPLES_DIR / s["image"]).exists()
    ]


if SAMPLES_DIR.exists():
    app.mount("/samples/files", StaticFiles(directory=SAMPLES_DIR), name="samples")
app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")


@app.get("/", include_in_schema=False)
def index() -> HTMLResponse:
    page = (UI_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(page.replace('<html lang="fr">', f'<html lang="{LANGUAGE}">', 1))
