#!/usr/bin/env python3
"""Write a CPU-optimized fp32 copy of the codec decoder next to the shipped fp16 one.

Two graph rewrites, both numerically at least as accurate as the shipped decoder:

1. fp16 -> fp32. ONNX Runtime's CPU provider runs the fp16 graph through layout transposes on
   ARM and casts on x86; fp32 avoids them. On a Jetson AGX Thor the decoder went from RTF 0.95
   to 0.80 at 8 threads.
2. Snake activations compute sin(a*x)^2. The CPU ``Sin`` kernel is scalar, so each Sin -> Pow(2)
   pair is replaced with a range reduction to [-pi/2, pi/2] and an odd degree-9 polynomial
   (max error 3.6e-6), squared. These are Mul/Add/Sub/Round, which MLAS vectorizes. Thor: RTF
   0.80 -> 0.71 at 8 threads.

The runtime picks up ``codec_decoder_fp32.onnx`` automatically when it exists; pass
``--codec-precision fp16`` to use the shipped decoder instead. Requires the ``onnx`` package.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

OUTPUT_NAME = "codec_decoder_fp32.onnx"


def to_fp32(model) -> None:
    import onnx
    from onnx import TensorProto, numpy_helper

    f16, f32 = TensorProto.FLOAT16, TensorProto.FLOAT

    def fix_tensor(tensor) -> None:
        if tensor.data_type == f16:
            values = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))

    def walk(graph) -> None:
        for tensor in graph.initializer:
            fix_tensor(tensor)
        for info in list(graph.input) + list(graph.output) + list(graph.value_info):
            if info.type.tensor_type.elem_type == f16:
                info.type.tensor_type.elem_type = f32
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR:
                    fix_tensor(attr.t)
                elif attr.type == onnx.AttributeProto.GRAPH:
                    walk(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        walk(sub)
                if attr.name in ("to", "dtype") and attr.type == onnx.AttributeProto.INT and attr.i == f16:
                    attr.i = f32

    walk(model.graph)


def fast_snake(model) -> int:
    from onnx import helper, numpy_helper

    graph = model.graph
    consumers = collections.defaultdict(list)
    for node in graph.node:
        for name in node.input:
            consumers[name].append(node)
    constants = {
        node.output[0]: numpy_helper.to_array(node.attribute[0].t)
        for node in graph.node
        if node.op_type == "Constant" and node.attribute and node.attribute[0].name == "value"
    }
    coefficients = {
        "inv_pi": 1 / np.pi, "pi": np.pi, "one": 1.0,
        "c3": -1 / 6, "c5": 1 / 120, "c7": -1 / 5040, "c9": 1 / 362880,
    }
    names = {}
    for key, value in coefficients.items():
        names[key] = f"snake_sin2_{key}"
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=np.float32), names[key]))

    replaced, dropped, nodes = 0, set(), []
    for node in graph.node:
        if id(node) in dropped:
            continue
        users = consumers[node.output[0]] if node.op_type == "Sin" else []
        exponent = constants.get(users[0].input[1]) if len(users) == 1 and users[0].op_type == "Pow" else None
        if exponent is None or not np.allclose(exponent, 2.0):
            nodes.append(node)
            continue
        power = users[0]
        dropped.add(id(power))
        prefix = f"snake_sin2_{replaced}_"

        def op(kind: str, inputs: list[str], out: str) -> str:
            nodes.append(helper.make_node(kind, inputs, [prefix + out], name=prefix + out))
            return prefix + out

        y = op("Mul", [node.input[0], names["inv_pi"]], "y")
        r = op("Mul", [op("Sub", [y, op("Round", [y], "k")], "f"), names["pi"]], "r")
        r2 = op("Mul", [r, r], "r2")
        p = op("Add", [op("Mul", [names["c9"], r2], "h9"), names["c7"]], "p7")
        p = op("Add", [op("Mul", [p, r2], "h7"), names["c5"]], "p5")
        p = op("Add", [op("Mul", [p, r2], "h5"), names["c3"]], "p3")
        p = op("Add", [op("Mul", [p, r2], "h3"), names["one"]], "p1")
        s = op("Mul", [p, r], "sin")
        nodes.append(helper.make_node("Mul", [s, s], [power.output[0]], name=prefix + "square"))
        replaced += 1
    del graph.node[:]
    graph.node.extend(nodes)
    return replaced


def main() -> None:
    import json

    import onnx

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=root / "model")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = json.loads((args.model_dir / "runtime_manifest.json").read_text(encoding="utf-8"))
    source = args.model_dir / manifest.get("codec_models", {}).get("fp16", "codec_decoder_fp16.onnx")
    target = args.model_dir / OUTPUT_NAME
    if target.exists() and not args.overwrite:
        raise SystemExit(f"{target} exists; pass --overwrite to rebuild it")

    model = onnx.load(str(source), load_external_data=True)
    to_fp32(model)
    replaced = fast_snake(model)
    # The shipped 0.1B codec fits in one ONNX file. Keeping its tensors inline
    # lets readers see the entire old or new model during a rebuild.
    with TemporaryDirectory(prefix=".codec-fp32-", dir=target.parent) as staging_dir:
        staged = Path(staging_dir) / target.name
        onnx.save(model, staged)
        onnx.checker.check_model(str(staged))
        staged.replace(target)
    print(f"wrote {target} (fp32, {replaced} Snake sin^2 rewritten)")


if __name__ == "__main__":
    main()
