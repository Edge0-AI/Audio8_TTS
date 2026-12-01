"""runtime_manifest.json may only name files inside the model package (issue #41)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("onnxruntime")

from arktts_runtime.runtime import ArkTtsRuntime, _package_file

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("ARKTTS_MODEL_DIR", str(ROOT / "model")))


@pytest.mark.parametrize("name", ["slow.onnx", "int8/slow.onnx"])
def test_names_inside_the_package_are_accepted(tmp_path, name) -> None:
    assert _package_file(tmp_path, name) == tmp_path / name


@pytest.mark.parametrize(
    "name",
    ["../victim/slow.onnx", "int8/../../slow.onnx", "/etc/slow.onnx", "..\\victim\\slow.onnx", "C:/slow.onnx", "", None],
)
def test_names_outside_the_package_are_rejected(tmp_path, name) -> None:
    with pytest.raises(ValueError):
        _package_file(tmp_path, name)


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


@pytest.mark.parametrize("key", ["slow_decode_models", "fast_models", "codec_models"])
def test_manifest_escape_is_rejected_before_loading(linked_package, tmp_path, key) -> None:
    manifest_path = linked_package / "runtime_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    victim = tmp_path / "victim"
    victim.mkdir()
    precision = manifest.get("default_codec_precision", "fp16") if key == "codec_models" else manifest["default_precision"]
    original = manifest.get(key, {}).get(precision)
    if original is None:
        pytest.skip(f"manifest has no {key}[{precision}]")
    shutil.copy(linked_package / original, victim / "graph.onnx")  # a real graph, so only the check can stop it
    manifest[key][precision] = "../victim/graph.onnx"
    manifest_path.unlink()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="outside the model package"):
        ArkTtsRuntime(linked_package, tmp_path / "voices", threads=1)
