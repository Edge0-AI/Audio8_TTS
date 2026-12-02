from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "optimize_codec.py"


def test_optimizer_overwrite_keeps_a_single_model_file(tmp_path) -> None:
    source = tmp_path / "codec_decoder_fp16.onnx"
    target = tmp_path / "codec_decoder_fp32.onnx"
    (tmp_path / "runtime_manifest.json").write_text("{}", encoding="utf-8")
    weights = onnx.numpy_helper.from_array(np.ones(1024, dtype=np.float16), name="weights")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["weights"], ["output"])],
        "codec",
        [],
        [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT16, [1024])],
        [weights],
    )
    onnx.save(onnx.helper.make_model(graph), source)

    command = [sys.executable, str(SCRIPT), "--model-dir", str(tmp_path)]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    first_build = target.read_bytes()
    subprocess.run(command + ["--overwrite"], cwd=tmp_path, check=True, capture_output=True)

    assert target.read_bytes() == first_build
    assert sorted(path.name for path in tmp_path.glob("codec_decoder_fp32*")) == [target.name]
    optimized = onnx.load(target, load_external_data=False)
    assert optimized.graph.initializer[0].data_type == onnx.TensorProto.FLOAT
