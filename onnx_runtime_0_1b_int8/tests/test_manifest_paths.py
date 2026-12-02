"""runtime_manifest.json may only name files inside the model package (issue #41)."""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
from unittest.mock import Mock

import pytest

pytest.importorskip("onnxruntime")

from arktts_runtime import runtime
from arktts_runtime.runtime import ArkTtsRuntime, _package_relative_path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("ARKTTS_MODEL_DIR", str(ROOT / "model")))


@pytest.mark.parametrize("name", ["slow.onnx", "int8/slow.onnx"])
def test_names_inside_the_package_are_accepted(name) -> None:
    assert _package_relative_path(name) == PurePosixPath(name)


@pytest.mark.parametrize(
    "name",
    ["../victim/slow.onnx", "int8/../../slow.onnx", "/etc/slow.onnx", "..\\victim\\slow.onnx", "C:/slow.onnx", "", None],
)
def test_names_outside_the_package_are_rejected(name) -> None:
    with pytest.raises(ValueError):
        _package_relative_path(name)


def _package_of_links(src: Path, dst: Path) -> None:
    """A package laid out like a Hugging Face cache snapshot: every file is a symlink to a blob elsewhere."""
    dst.mkdir()
    for item in src.iterdir():
        (dst / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())


@pytest.fixture()
def linked_package(tmp_path):
    if not (MODEL_DIR / "runtime_manifest.json").is_file():
        pytest.skip(f"model is not available: {MODEL_DIR}")
    package = tmp_path / "snapshot"
    _package_of_links(MODEL_DIR, package)
    return package


def test_symlinked_package_still_loads(linked_package, tmp_path) -> None:
    runtime = ArkTtsRuntime(linked_package, tmp_path / "voices", threads=1)
    assert runtime.slow is not None and runtime.decoder is not None


@pytest.mark.parametrize(
    ("key", "precision"),
    [("slow_decode_models", "int8"), ("fast_models", "int8"), ("codec_models", "fp16")],
)
def test_invalid_model_path_is_rejected_before_creating_any_session(
    tmp_path, monkeypatch, key, precision
) -> None:
    manifest = {
        "default_precision": "int8",
        "available_precisions": ["int8"],
        key: {precision: None},
    }
    (tmp_path / "runtime_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    create_session = Mock()
    monkeypatch.setattr(runtime, "_session", create_session)

    with pytest.raises(ValueError, match="invalid model file"):
        ArkTtsRuntime(tmp_path, tmp_path / "voices", threads=1)

    create_session.assert_not_called()
