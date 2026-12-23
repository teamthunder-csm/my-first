import os
import math
import urllib.request
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


MODEL_URL = (
    "https://huggingface.co/buildborderless/"
    "CommunityForensics-DeepfakeDet-ViT/"
    "resolve/main/onnx/model_int8.onnx"
)

MODEL_PATH = Path("/tmp/els_models/model_int8.onnx")

_model_session = None
_model_lock = Lock()


def download_model():
    """Download the ONNX model if it is not already cached."""

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH

    temporary_path = MODEL_PATH.with_suffix(".download")

    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "ELS-Deepfake-Detector"}
        )

        with urllib.request.urlopen(request, timeout=180) as response:
            with open(temporary_path, "wb") as file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)

        if temporary_path.stat().st_size < 1_000_000:
            raise RuntimeError("Downloaded model file is unexpectedly small.")

        temporary_path.replace(MODEL_PATH)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return MODEL_PATH


def get_model_session():
    """Load the model once and reuse it."""

    global _model_session

    if _model_session is None:
        with _model_lock:
            if _model_session is None:
                model_path = download_model()

                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1

                _model_session = ort.InferenceSession(
                    str(model_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"]
                )

    return _model_session


def preprocess_image(image_path):
    """Prepare an image using the model card's preprocessing."""

    image = Image.open(image_path)
    image = ImageOps.exif_transpose(image).convert("RGB")

    width, height = image.size

    if width == 0 or height == 0:
        raise ValueError("Invalid image dimensions.")

    scale = 440 / min(width, height)

    new_width = max(384, int(width * scale))
    new_height = max(384, int(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BICUBIC
    )

    left = (new_width - 384) // 2
    top = (new_height - 384) // 2

    image = image.crop((left, top, left + 384, top + 384))

    array = np.asarray(image, dtype=np.float32) / 255.0

    mean = np.array([0.4815, 0.4578, 0.4082], dtype=np.float32)
    std = np.array([0.2686, 0.2613, 0.2758], dtype=np.float32)

    array = (array - mean) / std
    array = array.transpose(2, 0, 1)
    array = np.expand_dims(array, axis=0)

    return array.astype(np.float32)


def detect_image(image_path):
    """Return the model's AI-generated image score."""

    session = get_model_session()
    image_array = preprocess_image(image_path)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    output = session.run(
        [output_name],
        {input_name: image_array}
    )[0]

    logit = float(np.asarray(output).reshape(-1)[0])

    if logit >= 0:
        probability = 1 / (1 + math.exp(-logit))
    else:
        exp_value = math.exp(logit)
        probability = exp_value / (1 + exp_value)

    return {
        "model": "CommunityForensics-DeepfakeDet-ViT-INT8",
        "ai_generated_score": round(probability, 4),
        "score_percentage": round(probability * 100, 2),
        "interpretation": (
            "Higher AI-generated likelihood"
            if probability >= 0.5
            else "Lower AI-generated likelihood"
        ),
        "warning": (
            "This is a model estimate, not definitive proof "
            "of image manipulation or authenticity."
        )
    }
