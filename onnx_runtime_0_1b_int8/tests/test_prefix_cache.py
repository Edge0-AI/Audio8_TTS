from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("ARKTTS_MODEL_DIR", str(ROOT / "model")))


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    if not (MODEL_DIR / "runtime_manifest.json").is_file():
        pytest.skip(f"model is not available: {MODEL_DIR}")
    import json

    from arktts_runtime.runtime import ArkTtsRuntime

    voices = tmp_path_factory.mktemp("voices")
    manifest = json.loads((MODEL_DIR / "runtime_manifest.json").read_text(encoding="utf-8"))
    codes = np.load(MODEL_DIR / manifest.get("reference_codes", "reference_codes.npy"))
    (voices / "default").mkdir()
    np.save(voices / "default" / "codes.npy", codes.astype(np.uint16))
    (voices / "default" / "meta.json").write_text(
        json.dumps(
            {
                "name": "default",
                "reference_text": manifest["reference_text"],
                "model_fingerprint": manifest["model_fingerprint"],
                "num_codebooks": int(manifest["num_codebooks"]),
                "frames": int(codes.shape[1]),
            }
        ),
        encoding="utf-8",
    )
    return ArkTtsRuntime(MODEL_DIR, voices, threads=4)


def test_shared_prefix_does_not_depend_on_target(runtime) -> None:
    codes, meta = runtime.voices.load("default")
    builder = runtime.prompt_builder
    shared = builder.shared_prefix_length(meta["reference_text"], codes)
    first = builder.build("你好，世界。", meta["reference_text"], codes)
    second = builder.build("A completely different sentence.", meta["reference_text"], codes)
    assert np.array_equal(first[:, :, :shared], second[:, :, :shared])
    assert not np.array_equal(first[:, :, : shared + 1], second[:, :, : shared + 1])


def test_prefix_cache_is_bit_identical(runtime) -> None:
    kwargs = {"text": "缓存前后结果必须一致。", "voice": "default", "max_new_tokens": 12, "seed": 7}
    runtime._prefix_cache.clear()
    size = runtime.prefix_cache_size
    try:
        runtime.prefix_cache_size = 0  # every call prefills from scratch
        uncached = np.stack(list(runtime.iter_codes(**kwargs)), axis=1)
        assert not runtime._prefix_cache
    finally:
        runtime.prefix_cache_size = size
    cold = np.stack(list(runtime.iter_codes(**kwargs)), axis=1)
    assert len(runtime._prefix_cache) == 1
    warm = np.stack(list(runtime.iter_codes(**kwargs)), axis=1)
    assert np.array_equal(uncached, cold)
    assert np.array_equal(cold, warm)


def test_iter_audio_single_chunk_matches_whole_decode(runtime) -> None:
    kwargs = {"text": "流水线测试。", "voice": "default", "max_new_tokens": 10, "seed": 3}
    frames: list[np.ndarray] = []
    chunks = list(runtime.iter_audio(chunk_frames=1000, frames_out=frames, **kwargs))
    codes = np.stack(frames, axis=1)
    assert len(chunks) == 1
    assert np.array_equal(chunks[0], runtime.decode_codes(codes))


def test_iter_audio_chunks_cover_every_frame(runtime) -> None:
    hop = int(runtime.manifest["codec_hop_length"])
    audio, codes = runtime.synthesize(
        pipeline=True, text="分块解码长度检查。", voice="default", max_new_tokens=10, seed=3
    )
    assert audio.size == codes.shape[1] * hop
