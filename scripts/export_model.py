"""Export trained Keras model to TFLite (float32 & float16) and optional ONNX, verifying parity."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, DEFAULT_IMAGE_SIZE, MODELS_DIR


def verify_tflite_parity(keras_model, tflite_path: Path, sample_batch: np.ndarray) -> Dict[str, float]:
    import tensorflow as tf

    keras_out = keras_model(sample_batch, training=False).numpy()
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    preds = []
    for i in range(sample_batch.shape[0]):
        interpreter.set_tensor(inp["index"], sample_batch[i : i + 1].astype(inp["dtype"]))
        interpreter.invoke()
        preds.append(interpreter.get_tensor(out["index"])[0])
    tflite_out = np.asarray(preds, dtype=np.float32)

    max_abs_diff = float(np.max(np.abs(keras_out - tflite_out)))
    top1_agreement = float(np.mean(np.argmax(keras_out, axis=1) == np.argmax(tflite_out, axis=1)))
    return {
        "max_abs_prob_diff": round(max_abs_diff, 6),
        "top1_agreement": round(top1_agreement, 4),
    }


def export_all(
    model_path: Path,
    image_size: int = DEFAULT_IMAGE_SIZE,
    export_onnx: bool = True,
) -> Dict[str, object]:
    import tensorflow as tf

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    keras_model = tf.keras.models.load_model(str(model_path), compile=False)
    stem = model_path.stem
    out_dir = model_path.parent
    saved_model_dir = out_dir / f"{stem}_saved_model"

    # Deterministic synthetic inputs in MobileNetV2 range [-1, 1] for parity check
    rng = np.random.default_rng(42)
    sample_batch = rng.uniform(-1.0, 1.0, size=(5, image_size, image_size, 3)).astype(np.float32)

    results: Dict[str, object] = {
        "keras": {
            "path": str(model_path),
            "size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        }
    }

    # Export TFLite FP32
    tflite_path = out_dir / f"{stem}.tflite"
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    tflite_model = converter.convert()
    tflite_path.write_bytes(tflite_model)
    results["tflite_fp32"] = {
        "path": str(tflite_path),
        "size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 2),
        "parity": verify_tflite_parity(keras_model, tflite_path, sample_batch),
    }

    # Export TFLite FP16 quantized (smaller mobile/edge artifact)
    tflite_fp16_path = out_dir / f"{stem}_fp16.tflite"
    converter_fp16 = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_fp16.target_spec.supported_types = [tf.float16]
    tflite_fp16_model = converter_fp16.convert()
    tflite_fp16_path.write_bytes(tflite_fp16_model)
    results["tflite_fp16"] = {
        "path": str(tflite_fp16_path),
        "size_mb": round(tflite_fp16_path.stat().st_size / (1024 * 1024), 2),
        "parity": verify_tflite_parity(keras_model, tflite_fp16_path, sample_batch),
    }

    # Optional ONNX export via SavedModel -> tf2onnx CLI
    if export_onnx:
        onnx_path = out_dir / f"{stem}.onnx"
        try:
            import tf2onnx  # noqa: F401

            if saved_model_dir.exists():
                shutil.rmtree(saved_model_dir)
            keras_model.export(str(saved_model_dir))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tf2onnx.convert",
                    "--saved-model",
                    str(saved_model_dir),
                    "--output",
                    str(onnx_path),
                    "--opset",
                    "15",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            # Verify ONNX Runtime parity
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            onnx_out = sess.run(None, {inp_name: sample_batch})[0]
            keras_out = keras_model(sample_batch, training=False).numpy()
            results["onnx"] = {
                "path": str(onnx_path),
                "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
                "parity": {
                    "max_abs_prob_diff": round(float(np.max(np.abs(keras_out - onnx_out))), 6),
                    "top1_agreement": round(float(np.mean(np.argmax(keras_out, axis=1) == np.argmax(onnx_out, axis=1))), 4),
                },
            }
        except ImportError:
            results["onnx"] = {
                "status": "skipped",
                "reason": "tf2onnx not installed. Install with: pip install tf2onnx",
            }
        except Exception as exc:
            results["onnx"] = {
                "status": "failed",
                "reason": str(exc),
            }

    out_report = ARTIFACTS_DIR / "export_report.json"
    out_report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FloraGuard AI model to TFLite/ONNX.")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "floraguard_mobilenetv2.keras"))
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--skip-onnx", action="store_true")
    args = parser.parse_args()

    report = export_all(Path(args.model), image_size=args.image_size, export_onnx=not args.skip_onnx)
    print(f"[export] Complete:\n{json.dumps(report, indent=2)}")


if __name__ == "__main__":
    main()
