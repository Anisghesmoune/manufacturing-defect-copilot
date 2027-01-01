"""Carte entière : zones trouvées par comparaison à une carte saine, puis nommées par le CNN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from core.pipeline import DOUBTFUL_ZONES, NOTHING_FOUND, ManufacturingCopilotPipeline
from modules.vision.locator import (
    BaseBoardLocator,
    FirstLocator,
    LocatedBoard,
    ReferenceBoardLocator,
    square_crop,
)
from modules.vision.predictor import CLASS_NAMES, BoardVisionPredictor, ONNXVisionPredictor, UnknownBoardError, build_vision_predictor

SIZE = (1200, 900)


def healthy_board() -> Image.Image:
    image = Image.new("RGB", SIZE, (10, 90, 40))
    draw = ImageDraw.Draw(image)
    for x in range(60, SIZE[0], 80):
        draw.rectangle((x, 0, x + 30, SIZE[1]), fill=(30, 130, 60))
    return image


def with_defects(*centers: tuple[int, int]) -> Image.Image:
    image = healthy_board()
    draw = ImageDraw.Draw(image)
    for x, y in centers:
        draw.ellipse((x - 15, y - 15, x + 15, y + 15), fill=(200, 160, 90))
    return image


class FakeSession:
    """Répond les classes données, l'une après l'autre."""

    def __init__(self, answers: list[tuple[str, float]]) -> None:
        self.answers = list(answers)
        self.runs = 0

    def get_inputs(self):
        return [type("I", (), {"name": "x"})]

    get_outputs = get_inputs

    def run(self, _, feeds):
        assert feeds["x"].shape == (1, 3, 224, 224)
        name, sure = self.answers[self.runs]
        self.runs += 1
        probs = np.full(len(CLASS_NAMES), (1 - sure) / (len(CLASS_NAMES) - 1))
        probs[CLASS_NAMES.index(name)] = sure
        return [np.log(probs)[None]]


@pytest.fixture
def references(tmp_path) -> Path:
    folder = tmp_path / "references"
    folder.mkdir()
    healthy_board().save(folder / "A.png")
    return folder


def predictor(references: Path, *answers: tuple[str, float]) -> BoardVisionPredictor:
    classifier = ONNXVisionPredictor("absent.onnx", session=FakeSession(list(answers)))
    return BoardVisionPredictor(classifier, ReferenceBoardLocator(references))


def save(image: Image.Image, tmp_path: Path) -> Path:
    path = tmp_path / "carte.png"
    image.save(path)
    return path


def test_each_defect_gets_one_centered_crop(references) -> None:
    centers = [(300, 200), (900, 700)]
    board = ReferenceBoardLocator(references).locate(with_defects(*centers))
    assert board.model == "A" and len(board.boxes) == 2
    for (x, y), box in zip(centers, board.boxes):
        assert abs((box[0] + box[2]) / 2 - x) < 6 and abs((box[1] + box[3]) / 2 - y) < 6


def test_crop_stays_inside_the_board() -> None:
    assert square_crop((0, 0, 20, 20), SIZE, 3.0, 64) == (0, 0, 64, 64)
    assert square_crop((1190, 890, 1200, 900), SIZE, 3.0, 64) == (1136, 836, 1200, 900)


def test_most_serious_defect_is_the_main_one_and_a_doubtful_zone_asks_for_review(references, tmp_path) -> None:
    path = save(with_defects((200, 150), (600, 450), (1000, 750)), tmp_path)
    out = predictor(references, ("short", 0.99), ("mouse_bite", 0.995), ("mouse_bite", 0.5)).predict(path)
    assert (out.defect_class.value, out.confidence) == ("short", 0.99)
    assert [r.needs_human_review for r in out.regions] == [False, False, True]
    assert out.needs_human_review


def test_a_difference_judged_normal_is_never_released(references, tmp_path) -> None:
    out = predictor(references, ("normal_ok", 0.99)).predict(save(with_defects((600, 450)), tmp_path))
    assert out.needs_human_review


def test_healthy_board_is_conform_without_calling_the_cnn(references, tmp_path) -> None:
    vision = predictor(references)
    out = vision.predict(save(healthy_board(), tmp_path))
    assert not out.is_defective and out.regions == [] and vision.classifier.session.runs == 0
    result = ManufacturingCopilotPipeline(vision=vision).run(tmp_path / "carte.png")
    assert result.route == "conform" and "%" not in result.report.event_summary


def test_unknown_whole_board_is_refused_but_a_closeup_is_accepted(references, tmp_path) -> None:
    vision = predictor(references, ("short", 0.9))
    with pytest.raises(UnknownBoardError):
        vision.predict(save(Image.new("RGB", SIZE, (200, 0, 0)), tmp_path))
    out = vision.predict(save(healthy_board().crop((0, 0, 224, 224)), tmp_path))
    assert out.board_model is None and out.defect_class.value == "short"


def test_report_treats_every_defect_type_and_counts_zones(references, tmp_path) -> None:
    path = save(with_defects((200, 150), (600, 450), (1000, 750)), tmp_path)
    vision = predictor(references, ("mouse_bite", 0.99), ("spur", 0.6), ("mouse_bite", 0.9))
    result = ManufacturingCopilotPipeline(vision=vision).run(path)
    assert "carte saine : 3." in result.report.event_summary
    assert DOUBTFUL_ZONES in result.review_reasons
    assert result.notices == [] and result.report.requires_human_validation
    assert [(s.defect_class.value, s.zones, s.needs_human_review) for s in result.report.sections] == [
        ("mouse_bite", [1, 3], False), ("spur", [2], True),
    ]
    first = result.report.corrective_actions[0]
    assert "zone 2 (confiance 60 %, sous le seuil" in first and "zone 1" not in first


# --- Carte sans photo saine : YOLO ---


class FakeYolo(BaseBoardLocator):
    def __init__(self, *boxes) -> None:
        self.boxes = list(boxes)
        self.calls = 0

    def locate(self, image):
        self.calls += 1
        return LocatedBoard(None, self.boxes, "yolo") if max(image.size) > 1000 else None


def with_yolo(references: Path, yolo: FakeYolo, *answers: tuple[str, float]) -> BoardVisionPredictor:
    classifier = ONNXVisionPredictor("absent.onnx", session=FakeSession(list(answers)))
    return BoardVisionPredictor(classifier, FirstLocator(ReferenceBoardLocator(references), yolo))


UNKNOWN = Image.new("RGB", SIZE, (200, 0, 0))


def test_yolo_is_used_only_without_a_healthy_photo(references, tmp_path) -> None:
    yolo = FakeYolo((0, 0, 100, 100))
    vision = with_yolo(references, yolo, ("short", 0.99), ("spur", 0.99), ("short", 0.99))
    known = vision.predict(save(with_defects((600, 450)), tmp_path))
    assert (known.located_by, known.board_model, yolo.calls) == ("reference", "A", 0)
    unknown = vision.predict(save(UNKNOWN, tmp_path))
    assert (unknown.located_by, unknown.board_model, unknown.defect_class.value) == ("yolo", None, "spur")
    closeup = vision.predict(save(UNKNOWN.crop((0, 0, 224, 224)), tmp_path))
    assert closeup.located_by is None and closeup.regions == []


def test_a_board_is_never_released_because_yolo_found_nothing(references, tmp_path) -> None:
    path = save(UNKNOWN, tmp_path)
    pipeline = ManufacturingCopilotPipeline(vision=with_yolo(references, FakeYolo()))
    for ticket in (None, "Contrôle périodique du lot, rien à signaler."):
        result = pipeline.run(path, ticket)
        assert result.route != "conform" and result.report.requires_human_validation
        assert NOTHING_FOUND in result.review_reasons
        assert "YOLO n'a signalé aucune zone" in result.report.event_summary
        assert "carte saine" not in result.report.event_summary and "%" not in result.report.detected_defect


def test_a_yolo_zone_judged_normal_is_marked_for_review(references, tmp_path) -> None:
    boxes = ((0, 0, 100, 100), (200, 200, 300, 300))
    vision = with_yolo(references, FakeYolo(*boxes), ("short", 0.99), ("normal_ok", 0.99))
    result = ManufacturingCopilotPipeline(vision=vision).run(save(UNKNOWN, tmp_path))
    assert [r.needs_human_review for r in result.vision.regions] == [False, True]
    assert "zone 2 (signalée par YOLO, mais jugée sans défaut par le CNN)" in result.report.corrective_actions[0]
    assert "signalées par YOLO : 2." in result.report.event_summary


def test_missing_yolo_file_keeps_the_comparison(references, tmp_path) -> None:
    onnx = tmp_path / "cnn.onnx"
    onnx.write_bytes(b"")
    config = {"vision": {"onnx_path": str(onnx), "locator": "reference_then_yolo", "references_dir": str(references), "yolo_path": str(tmp_path / "absent.onnx")}}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("onnxruntime.InferenceSession", lambda *a, **k: FakeSession([]))
        vision = build_vision_predictor(config)
    assert isinstance(vision.locator, ReferenceBoardLocator)


@pytest.mark.parametrize("known", [True, False])
def test_zones_all_judged_normal_are_not_called_conform(references, tmp_path, known) -> None:
    vision = with_yolo(references, FakeYolo((0, 0, 100, 100)), ("normal_ok", 0.99))
    image = with_defects((600, 450)) if known else UNKNOWN
    result = ManufacturingCopilotPipeline(vision=vision).run(save(image, tmp_path))
    assert result.route != "conform" and result.report.requires_human_validation
    text = result.report.detected_defect + result.report.event_summary
    assert "Aucun défaut reconnu" in text and "onforme" not in text
