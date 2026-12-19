#!/usr/bin/env python3
"""Verify actor40.onnx with onnxruntime (no torch import in this process).

    python verify_onnx.py --model actor40.onnx --vectors parity_vectors.npz --report parity_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--latency-iters", type=int, default=2000)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    model_path = args.model.resolve()
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    graph = model.graph

    def io(node: onnx.ValueInfoProto) -> dict:
        tensor = node.type.tensor_type
        return dict(name=node.name, elem_type=tensor.elem_type,
                    shape=[d.dim_param or d.dim_value for d in tensor.shape.dim])

    summary = dict(
        inputs=[io(i) for i in graph.input],
        outputs=[io(o) for o in graph.output],
        opset=[(o.domain or "ai.onnx", o.version) for o in model.opset_import],
        ir_version=model.ir_version,
        operators=[n.op_type for n in graph.node],
        initializers=[dict(name=t.name, dims=list(t.dims)) for t in graph.initializer],
    )
    if summary["inputs"][0]["name"] != "observation" or summary["outputs"][0]["name"] != "action":
        raise RuntimeError(f"Unexpected IO names: {summary['inputs']} -> {summary['outputs']}")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    data = np.load(args.vectors)
    raw = data["raw_observations"].astype(np.float32)
    expected = data["expected_actions"].astype(np.float32)
    got = session.run(["action"], {"observation": raw})[0]

    if got.dtype != np.float32 or got.shape != expected.shape:
        raise RuntimeError(f"Unexpected output dtype/shape {got.dtype}/{got.shape}")
    if not np.isfinite(got).all():
        raise RuntimeError("ONNX output contains NaN/Inf")
    abs_err = np.abs(got - expected)
    max_err = float(abs_err.max())
    if max_err > args.tolerance:
        raise RuntimeError(f"parity failed: max_abs_error={max_err}")

    rng = np.random.default_rng(args.seed)
    batch_checks = {}
    for batch in (1, 2, 7, 64):
        chunk = rng.uniform(-2.0, 2.0, (batch, 40)).astype(np.float32)
        chunk[:, 0:24] = rng.uniform(0.0, 12.0, (batch, 24))
        out = session.run(["action"], {"observation": chunk})[0]
        if out.shape != (batch, 2) or not np.isfinite(out).all() or float(np.abs(out).max()) > 1.0 + 1e-6:
            raise RuntimeError(f"dynamic batch {batch} failed: shape={out.shape}")
        batch_checks[str(batch)] = "ok"

    # batch-1 CPU latency on this host
    one = raw[:1].copy()
    for _ in range(200):
        session.run(["action"], {"observation": one})
    timings = np.empty(args.latency_iters)
    for index in range(args.latency_iters):
        start = time.perf_counter_ns()
        session.run(["action"], {"observation": one})
        timings[index] = (time.perf_counter_ns() - start) / 1e6

    report = dict(
        status="PASS",
        model=str(model_path),
        model_size_bytes=model_path.stat().st_size,
        actor_sha256=sha256_file(model_path),
        onnx_version=onnx.__version__,
        onnxruntime_version=ort.__version__,
        providers=session.get_providers(),
        graph=summary,
        parity=dict(samples=int(raw.shape[0]), max_abs_error=max_err,
                    mean_abs_error=float(abs_err.mean()), tolerance=args.tolerance,
                    output_min=float(got.min()), output_max=float(got.max()),
                    saturation_fraction=float((np.abs(got) >= 0.999).mean()),
                    dynamic_batch_checks=batch_checks),
        latency_ms=dict(p50=float(np.percentile(timings, 50)), p95=float(np.percentile(timings, 95)),
                        p99=float(np.percentile(timings, 99)), mean=float(timings.mean()),
                        note="onnxruntime CPU, batch=1, py3.9 host; measure again on the target Linux box"),
    )
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[verify] PASS:", json.dumps({"max_abs_error": max_err, "latency_ms": report["latency_ms"]}))


if __name__ == "__main__":
    main()
