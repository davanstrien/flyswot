"""Shared pytest fixtures for fast, offline-by-default tests."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import huggingface_hub
import pytest
from huggingface_hub.utils import LocalEntryNotFoundError
from PIL import Image

from flyswot import cli_inference, models

TEST_FILES_DIR = Path(__file__).resolve().parent / "test_files"


class FakeImageClassificationPipeline:
    """Offline stand-in for a transformers image-classification pipeline.

    Opens each image with Pillow so corrupt-image error paths behave identically
    to the real pipeline, then returns deterministic class scores.
    """

    DEFAULT_PREDICTIONS: tuple[dict[str, Any], ...] = (
        {"label": "flysheet", "score": 0.85},
        {"label": "front_endpaper", "score": 0.10},
        {"label": "other", "score": 0.05},
    )

    def _predict_one(self, image_path: str | Path, top_k: int | None = None) -> list[dict[str, Any]]:
        with Image.open(image_path) as img:
            img.load()
        preds = [dict(item) for item in self.DEFAULT_PREDICTIONS]
        return preds[:top_k] if top_k is not None else preds

    def __call__(
        self,
        images: str | Path | list[str | Path],
        *,
        batch_size: int | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]] | list[list[dict[str, Any]]]:
        if isinstance(images, (str, Path)):
            return self._predict_one(images, top_k=top_k)
        return [self._predict_one(img, top_k=top_k) for img in images]


@pytest.fixture(autouse=True)
def mock_hf_pipeline(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> FakeImageClassificationPipeline | None:
    """Mock transformers loading/pipeline for unit tests so no HF Hub network calls occur.

    Skipped automatically for tests marked with ``@pytest.mark.integration``.
    """
    if "integration" in request.keywords:
        return None

    fake_pipeline = FakeImageClassificationPipeline()

    def _fake_model_from_pretrained(model_id: str, *args: Any, **kwargs: Any) -> MagicMock:
        return MagicMock(name=f"FakeModel({model_id})")

    def _fake_processor_from_pretrained(model_id: str, *args: Any, **kwargs: Any) -> MagicMock:
        return MagicMock(name=f"FakeImageProcessor({model_id})")

    def _fake_pipeline(task: str, *args: Any, **kwargs: Any) -> FakeImageClassificationPipeline:
        if task != "image-classification":
            raise ValueError(f"Unexpected pipeline task: {task}")
        return fake_pipeline

    monkeypatch.setattr(
        cli_inference.AutoModelForImageClassification,
        "from_pretrained",
        staticmethod(_fake_model_from_pretrained),
    )
    monkeypatch.setattr(
        cli_inference.AutoImageProcessor,
        "from_pretrained",
        staticmethod(_fake_processor_from_pretrained),
    )
    monkeypatch.setattr(cli_inference, "pipeline", _fake_pipeline)
    return fake_pipeline


@pytest.fixture(scope="session")
def _fake_hf_snapshot_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a single reusable local snapshot directory for offline model tests."""
    snapshot_dir = tmp_path_factory.mktemp("fake_hf_snapshot")
    shutil.copyfile(TEST_FILES_DIR / "test_vocab.txt", snapshot_dir / "vocab.txt")
    (snapshot_dir / "README.md").write_text("# Fake Model Card\n\nOffline test fixture.\n", encoding="utf-8")
    (snapshot_dir / "20210331.onnx").write_bytes(b"fake-onnx")
    return snapshot_dir


@pytest.fixture(autouse=True)
def mock_hf_hub_models(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    _fake_hf_snapshot_dir: Path,
) -> Path | None:
    """Mock HF Hub snapshot/README downloads in ``flyswot.models`` for offline unit tests.

    Skipped automatically for tests marked with ``@pytest.mark.integration``.
    """
    if "integration" in request.keywords:
        return None

    def _fake_snapshot_download(*args: Any, **kwargs: Any) -> str:
        return str(_fake_hf_snapshot_dir)

    def _fake_requests_get(url: str, *args: Any, **kwargs: Any) -> MagicMock:
        response = MagicMock(name="FakeResponse")
        response.text = f"# Model Card\n\nOffline fixture for {url}\n"
        response.raise_for_status.return_value = None
        return response

    monkeypatch.setattr(models, "snapshot_download", _fake_snapshot_download)
    monkeypatch.setattr(models.requests, "get", _fake_requests_get)
    return _fake_hf_snapshot_dir


@pytest.fixture
def cached_model_snapshot() -> Callable[[str], str]:
    """Return a helper resolving a locally cached HF Hub model snapshot.

    When ``HF_HUB_OFFLINE=1`` is set, only the local cache is consulted and the
    test is skipped if the requested snapshot is absent.
    """

    def _get_snapshot(repo_id: str) -> str:
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        try:
            return huggingface_hub.snapshot_download(repo_id, local_files_only=offline)
        except LocalEntryNotFoundError:
            if offline:
                pytest.skip(f"HF Hub snapshot for {repo_id!r} is not cached locally (HF_HUB_OFFLINE=1)")
            raise

    return _get_snapshot
