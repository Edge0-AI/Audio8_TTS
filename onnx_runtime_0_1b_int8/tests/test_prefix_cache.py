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


def test_iter_audio_matches_expected_pcm_at_window_boundaries(runtime, monkeypatch) -> None:
    from arktts_runtime.runtime import PIPELINE_CHUNK_FRAMES, PIPELINE_LEFT_CONTEXT

    hop = int(runtime.manifest["codec_hop_length"])
    chunk = PIPELINE_CHUNK_FRAMES
    context = PIPELINE_LEFT_CONTEXT
    first_sliding_chunk = (context // chunk + 1) * chunk
    frame_count = first_sliding_chunk + chunk + 5
    reference, _ = runtime.voices.load("default")
    repetitions = (frame_count + reference.shape[1] - 1) // reference.shape[1]
    codes = np.tile(reference, (1, repetitions))[:, :frame_count]
    monkeypatch.setattr(runtime, "iter_codes", lambda **kwargs: iter(codes.T))

    chunks = list(runtime.iter_audio())
    assert [piece.size for piece in chunks] == [chunk * hop] * (frame_count // chunk) + [5 * hop]

    # Until the window starts moving, every chunk has the full history.
    full = runtime.decode_codes(codes)
    full_context_chunks = chunks[: first_sliding_chunk // chunk]
    np.testing.assert_allclose(
        np.concatenate(full_context_chunks), full[: first_sliding_chunk * hop], atol=1e-3
    )

    # Compare the first window that drops history and the final partial chunk
    # with separate decoder calls using exactly the history available to each.
    sliding_start = first_sliding_chunk - context
    tail_start = sliding_start + chunk
    first_window = runtime.decode_codes(codes[:, sliding_start : frame_count - 5])
    last_window = runtime.decode_codes(codes[:, tail_start:])
    np.testing.assert_allclose(chunks[-2], first_window[-chunk * hop :], atol=1e-3)
    np.testing.assert_allclose(chunks[-1], last_window[-5 * hop :], atol=1e-3)
