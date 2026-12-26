"""Benchmark inference latency & model footprint across Keras, TFLite, and ONNX runtimes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, DEFAULT_IMAGE_SIZE, MODELS_DIR


def benchmark_keras(path: Path, image_size: int, runs: int) -> dict:
    import tensorflow as tf

    model = tf.keras.models.load_model(str(path), compile=False)
    x = np.random.uniform(-1.0, 1.0, size=(1, image_size, image_size, 3)).astype(np.float32)
    for _ in range(5):
        _ = model(x, training=False)
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(x, training=False).numpy()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return {
        "runtime": "keras",
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "runs": runs,
    }


def benchmark_tflite(path: Path, image_size: int, runs: int) -> dict:
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    x = np.random.uniform(-1.0, 1.0, size=(1, image_size, image_size, 3)).astype(inp["dtype"])
    for _ in range(5):
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        _ = interpreter.get_tensor(out["index"])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return {
        "runtime": "tflite",
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "runs": runs,
    }


def benchmark_onnx(path: Path, image_size: int, runs: int) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = np.random.uniform(-1.0, 1.0, size=(1, image_size, image_size, 3)).astype(np.float32)
    for _ in range(5):
        _ = sess.run(None, {inp_name: x})
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp_name: x})
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return {
        "runtime": "onnxruntime_cpu",
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference latency across exported model formats.")
    parser.add_argument("--stem", type=str, default="floraguard_mobilenetv2")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()

    results = []
    k_path = MODELS_DIR / f"{args.stem}.keras"
    t_path = MODELS_DIR / f"{args.stem}.tflite"
    t16_path = MODELS_DIR / f"{args.stem}_fp16.tflite"
    o_path = MODELS_DIR / f"{args.stem}.onnx"

    if k_path.exists():
        results.append(benchmark_keras(k_path, args.image_size, args.runs))
    if t_path.exists():
        results.append(benchmark_tflite(t_path, args.image_size, args.runs))
    if t16_path.exists():
        results.append(benchmark_tflite(t16_path, args.image_size, args.runs))
    if o_path.exists():
        results.append(benchmark_onnx(o_path, args.image_size, args.runs))

    payload = {"image_size": args.image_size, "runs_per_runtime": args.runs, "benchmarks": results}
    out = ARTIFACTS_DIR / "benchmark_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[benchmark]\n{json.dumps(payload, indent=2)}")


if __name__ == "__main__":
    main()
