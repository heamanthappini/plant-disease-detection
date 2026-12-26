"""Singleton multi-runtime inference engine (Keras, TFLite, ONNX Runtime).

Guarantees:
- Never fabricates predictions when no trained model exists.
- Applies MobileNetV2 preprocess_input EXACTLY ONCE (`x / 127.5 - 1.0`).
- Enforces configurable concurrency limit and explicit uncertainty rejection.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ml.config import ARTIFACTS_DIR, MODELS_DIR, parse_class_label
from ml.evaluation.calibration import (
    UNCERTAIN_MESSAGE_V2,
    apply_temperature_scaling,
    get_confidence_tier,
)
from ml.explainability.gradcam import generate_gradcam_explanation
from ml.explainability.severity import estimate_experimental_severity
from ml.inference.tta import predict_with_tta
from ml.preprocessing.image_utils import (
    assess_image_quality,
    compute_softmax_entropy,
    preprocess_for_mobilenetv2,
)

UNCERTAIN_MESSAGE = UNCERTAIN_MESSAGE_V2


class InferenceEngine:
    """Thread-safe singleton model loader supporting Keras, TFLite, and ONNX."""

    _instance: Optional["InferenceEngine"] = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model_path: Optional[Path] = None
        self._engine_type: str = os.getenv("INFERENCE_ENGINE", "keras").lower()
        self._keras_model: Any = None
        self._keras_infer_fn: Any = None
        self._tflite_interpreter: Any = None
        self._onnx_session: Any = None
        self._class_names: List[str] = []
        self._image_size: int = int(os.getenv("DEFAULT_IMAGE_SIZE", "224"))
        self._confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))
        self._entropy_threshold: float = float(os.getenv("ENTROPY_THRESHOLD", "0.68"))
        self._temperature: float = 1.0
        self._calibration_info: Dict[str, Any] = {}
        self._model_metadata: Dict[str, Any] = {}
        self._loaded_at: Optional[float] = None
        max_conc = max(1, int(os.getenv("MAX_INFERENCE_CONCURRENCY", "2")))
        self._semaphore = threading.Semaphore(max_conc)

    @classmethod
    def get_instance(cls) -> "InferenceEngine":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _resolve_paths(
        self,
        model_path: Optional[str | Path] = None,
        class_names_path: Optional[str | Path] = None,
    ) -> tuple[Optional[Path], Path]:
        default_model = Path(
            os.getenv("ACTIVE_MODEL_PATH", MODELS_DIR / "floraguard_mobilenetv2.keras")
        )
        mpath = Path(model_path) if model_path else default_model
        cpath = (
            Path(class_names_path)
            if class_names_path
            else Path(os.getenv("CLASS_NAMES_PATH", ARTIFACTS_DIR / "class_names.json"))
        )
        if not mpath.exists():
            # Check alternative exported formats if configured engine matches
            if self._engine_type == "tflite":
                alt = MODELS_DIR / "floraguard_mobilenetv2.tflite"
                if alt.exists():
                    mpath = alt
            elif self._engine_type == "onnx":
                alt = MODELS_DIR / "floraguard_mobilenetv2.onnx"
                if alt.exists():
                    mpath = alt
        return (mpath if mpath.exists() else None), cpath

    def load_if_available(
        self,
        model_path: Optional[str | Path] = None,
        class_names_path: Optional[str | Path] = None,
        force_reload: bool = False,
    ) -> bool:
        """Load active model into memory if present. Returns True if loaded."""
        with self._lock:
            resolved_model, resolved_classes = self._resolve_paths(model_path, class_names_path)
            if resolved_model is None or not resolved_classes.exists():
                return False

            if (
                not force_reload
                and self._is_loaded()
                and self._model_path == resolved_model
            ):
                return True

            with open(resolved_classes, "r", encoding="utf-8") as f:
                self._class_names = json.load(f)

            # Read optional preprocessing config & metadata
            prep_cfg_path = Path(
                os.getenv("PREPROCESSING_CONFIG_PATH", ARTIFACTS_DIR / "preprocessing_config.json")
            )
            if prep_cfg_path.exists():
                try:
                    pcfg = json.loads(prep_cfg_path.read_text(encoding="utf-8"))
                    self._image_size = int(pcfg.get("image_size", self._image_size))
                except Exception:
                    pass

            meta_path = resolved_model.with_suffix(".metadata.json")
            if meta_path.exists():
                try:
                    self._model_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                    self._image_size = int(self._model_metadata.get("image_size", self._image_size))
                except Exception:
                    self._model_metadata = {}
            else:
                self._model_metadata = {}

            # Load temperature-scaling calibration artifact if available
            cal_path = Path(os.getenv("CALIBRATION_PATH", ARTIFACTS_DIR / "calibration.json"))
            self._temperature = 1.0
            self._calibration_info = {}
            if cal_path.exists():
                try:
                    self._calibration_info = json.loads(cal_path.read_text(encoding="utf-8"))
                    t_val = float(self._calibration_info.get("temperature", 1.0))
                    if 0.05 <= t_val <= 10.0:
                        self._temperature = t_val
                except Exception:
                    self._temperature = 1.0
                    self._calibration_info = {}

            # Reset previous runtimes
            self._keras_model = None
            self._keras_infer_fn = None
            self._tflite_interpreter = None
            self._onnx_session = None

            suffix = resolved_model.suffix.lower()
            if suffix == ".tflite":
                import tensorflow as tf

                interpreter = tf.lite.Interpreter(model_path=str(resolved_model))
                interpreter.allocate_tensors()
                self._tflite_interpreter = interpreter
                self._engine_type = "tflite"
            elif suffix == ".onnx":
                import onnxruntime as ort

                self._onnx_session = ort.InferenceSession(
                    str(resolved_model),
                    providers=["CPUExecutionProvider"],
                )
                self._engine_type = "onnx"
            else:
                import tensorflow as tf

                self._keras_model = tf.keras.models.load_model(str(resolved_model), compile=False)

                @tf.function(reduce_retracing=True)
                def _fast_forward(x):
                    return self._keras_model(x, training=False)

                # Warm-up graph trace once at load time
                _ = _fast_forward(np.zeros((1, self._image_size, self._image_size, 3), dtype=np.float32))
                self._keras_infer_fn = _fast_forward
                self._engine_type = "keras"

            self._model_path = resolved_model
            self._loaded_at = time.time()
            return True

    def _is_loaded(self) -> bool:
        return any(
            x is not None
            for x in (self._keras_model, self._tflite_interpreter, self._onnx_session)
        )

    @property
    def is_ready(self) -> bool:
        if self._is_loaded():
            return True
        return self.load_if_available()

    def get_model_info(self) -> Dict[str, Any]:
        ready = self.is_ready
        if not ready:
            return {
                "status": "model_not_trained",
                "message": (
                    "No trained MobileNetV2 model is currently available. "
                    "Run scripts/setup_project.py or train via the AI Training Center."
                ),
                "engine": self._engine_type,
                "num_classes": 0,
                "image_size": self._image_size,
                "model_path": None,
                "model_size_mb": None,
                "architecture": "MobileNetV2",
                "is_smoke_test": False,
                "metadata": {},
            }
        assert self._model_path is not None
        size_mb = round(self._model_path.stat().st_size / (1024 * 1024), 2)
        return {
            "status": "ready",
            "message": "Trained model loaded and ready for inference.",
            "engine": self._engine_type,
            "model_path": str(self._model_path),
            "model_name": self._model_path.name,
            "model_size_mb": size_mb,
            "architecture": self._model_metadata.get("architecture", "MobileNetV2"),
            "version": self._model_metadata.get("run_name", self._model_path.stem),
            "num_classes": len(self._class_names),
            "class_names": self._class_names,
            "image_size": self._image_size,
            "confidence_threshold": self._confidence_threshold,
            "is_smoke_test": bool(self._model_metadata.get("is_smoke_test", False)),
            "trained_at": self._model_metadata.get("trained_at"),
            "metadata": self._model_metadata,
        }

    def _run_forward(self, batch_input: np.ndarray) -> np.ndarray:
        """Run forward pass across active backend runtime."""
        if self._keras_infer_fn is not None:
            return self._keras_infer_fn(batch_input).numpy()
        if self._keras_model is not None:
            return self._keras_model(batch_input, training=False).numpy()
        if self._tflite_interpreter is not None:
            inp = self._tflite_interpreter.get_input_details()[0]
            out = self._tflite_interpreter.get_output_details()[0]
            self._tflite_interpreter.set_tensor(inp["index"], batch_input.astype(inp["dtype"]))
            self._tflite_interpreter.invoke()
            return self._tflite_interpreter.get_tensor(out["index"])
        if self._onnx_session is not None:
            inp_name = self._onnx_session.get_inputs()[0].name
            return self._onnx_session.run(None, {inp_name: batch_input.astype(np.float32)})[0]
        raise RuntimeError("No inference runtime is loaded.")

    def predict(
        self,
        pil_image: Image.Image,
        include_severity: bool = True,
        use_tta: bool = False,
    ) -> Dict[str, Any]:
        """Run quality screening, MobileNetV2 inference (optional TTA), temperature calibration, and 5-tier reliability."""
        if not self.is_ready:
            return {
                "status": "model_not_trained",
                "message": (
                    "Model not trained. Please download a dataset and train MobileNetV2 "
                    "before running predictions."
                ),
            }

        quality = assess_image_quality(pil_image)
        t0 = time.perf_counter()
        tta_meta: Optional[Dict[str, Any]] = None

        with self._semaphore:
            if use_tta and self._keras_model is not None:
                with self._lock:
                    tta_out = predict_with_tta(
                        pil_image,
                        batch_forward_fn=lambda b: self._run_forward(b),
                        image_size=self._image_size,
                        include_rotations=False,
                    )
                raw_probs = tta_out["probs"]
                tta_meta = {
                    "enabled": True,
                    "num_views": tta_out["num_views"],
                    "view_agreement": tta_out["view_agreement"],
                }
            else:
                x = preprocess_for_mobilenetv2(pil_image, image_size=self._image_size)
                batch = np.expand_dims(x, axis=0)
                with self._lock:
                    raw_probs = self._run_forward(batch)[0].astype(np.float64)

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raw_probs = np.clip(raw_probs, 0.0, 1.0)
        prob_sum = float(np.sum(raw_probs))
        raw_probs = raw_probs / prob_sum if prob_sum > 0 else raw_probs

        # Apply genuine NLL-fitted temperature scaling when available
        cal_applied = abs(self._temperature - 1.0) > 1e-4
        probs = apply_temperature_scaling(raw_probs, self._temperature) if cal_applied else raw_probs

        entropy = compute_softmax_entropy(probs)
        top_k_idx = np.argsort(probs)[::-1][: min(3, len(self._class_names))]
        top_predictions = []
        for idx in top_k_idx:
            raw_lbl = self._class_names[int(idx)]
            parsed = parse_class_label(raw_lbl)
            top_predictions.append(
                {
                    "class_index": int(idx),
                    "class_label": raw_lbl,
                    "crop": parsed["crop"],
                    "disease": parsed["disease"],
                    "is_healthy": parsed["is_healthy"],
                    "confidence": round(float(probs[int(idx)]), 5),
                    "confidence_raw": round(float(raw_probs[int(idx)]), 5),
                }
            )

        best = top_predictions[0]
        tier = get_confidence_tier(best["confidence"])
        is_uncertain = (
            best["confidence"] < self._confidence_threshold
            or entropy > self._entropy_threshold
            or bool(quality.get("likely_non_leaf", False))
        )

        severity = None
        if include_severity and not is_uncertain:
            severity = estimate_experimental_severity(
                pil_image, is_healthy=bool(best["is_healthy"])
            )

        return {
            "status": "uncertain" if is_uncertain else "ok",
            "message": UNCERTAIN_MESSAGE if is_uncertain else f"Prediction completed ({tier['tier_label']}).",
            "predicted_class_index": best["class_index"],
            "predicted_class_label": best["class_label"],
            "crop": best["crop"],
            "disease": best["disease"],
            "is_healthy": best["is_healthy"],
            "confidence": best["confidence"],
            "confidence_raw": best["confidence_raw"],
            "calibration_applied": cal_applied,
            "temperature": round(self._temperature, 5),
            "reliability_tier": "unreliable" if is_uncertain else tier["tier_key"],
            "reliability_label": "Unable to identify reliably" if is_uncertain else tier["tier_label"],
            "entropy": round(entropy, 4),
            "is_uncertain": is_uncertain,
            "tta": tta_meta,
            "top_predictions": top_predictions,
            "quality_check": quality,
            "severity_estimate": severity,
            "model_version": self._model_metadata.get(
                "run_name", self._model_path.stem if self._model_path else "unknown"
            ),
            "is_smoke_test_model": bool(self._model_metadata.get("is_smoke_test", False)),
            "inference_engine": self._engine_type,
            "inference_time_ms": infer_ms,
            "confidence_note": (
                f"Temperature-scaled calibrated probability (T={self._temperature:.3f}, fitted on held-out calibration split)."
                if cal_applied
                else "Raw uncalibrated softmax probability (no calibration artifact loaded)."
            ),
        }

    def explain(
        self,
        pil_image: Image.Image,
        class_index: Optional[int] = None,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        """Generate authentic Grad-CAM heatmap using the loaded Keras MobileNetV2 model."""
        if not self.is_ready:
            return {
                "status": "model_not_trained",
                "message": "Model not trained. Train MobileNetV2 to enable Grad-CAM explanations.",
            }

        with self._lock:
            keras_model = self._keras_model
            if keras_model is None:
                # Try loading companion Keras model for gradient computation
                keras_path = MODELS_DIR / "floraguard_mobilenetv2.keras"
                if keras_path.exists():
                    import tensorflow as tf

                    keras_model = tf.keras.models.load_model(str(keras_path), compile=False)
                else:
                    return {
                        "status": "gradcam_unavailable",
                        "message": (
                            "Grad-CAM requires differentiable Keras weights (.keras). "
                            "Current inference runtime is TFLite/ONNX without companion .keras file."
                        ),
                    }

            t0 = time.perf_counter()
            result = generate_gradcam_explanation(
                model=keras_model,
                pil_image=pil_image,
                class_index=class_index,
                alpha=alpha,
                image_size=self._image_size,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        idx = int(result["target_class_index"])
        raw_lbl = self._class_names[idx] if 0 <= idx < len(self._class_names) else str(idx)
        parsed = parse_class_label(raw_lbl)
        return {
            "status": "ok",
            "class_label": raw_lbl,
            "crop": parsed["crop"],
            "disease": parsed["disease"],
            "is_healthy": parsed["is_healthy"],
            "processing_time_ms": elapsed_ms,
            **result,
        }
