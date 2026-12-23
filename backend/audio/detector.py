import os
import numpy as np
import librosa
import onnxruntime as ort
from huggingface_hub import hf_hub_download


MODEL_ID = "Tamarillo/voice-deepfake-guard-tiny-en"
MODEL_FILE = "onnx/model_quantized.onnx"

SAMPLE_RATE = 16000
WINDOW_SECONDS = 4
CALIBRATION_TEMPERATURE = 1.9555

_audio_session = None


def get_audio_session():
    global _audio_session

    if _audio_session is None:
        model_path = hf_hub_download(
            repo_id=MODEL_ID,
            filename=MODEL_FILE
        )

        _audio_session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

    return _audio_session


def softmax(values):
    values = values - np.max(values)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values)


def predict_audio_window(session, audio_window):

    audio_window = audio_window.astype(np.float32)

    # Normalize audio as expected by the model
    audio_window = (
        audio_window - np.mean(audio_window)
    ) / (np.sqrt(np.var(audio_window)) + 1e-7)

    input_name = session.get_inputs()[0].name

    logits = session.run(
        None,
        {input_name: audio_window[None, :]}
    )[0][0]

    probabilities = softmax(
        logits / CALIBRATION_TEMPERATURE
    )

    # Model output order: fake, real
    return {
        "fake_probability": float(probabilities[0]),
        "real_probability": float(probabilities[1])
    }


def analyze_audio(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError("Audio file not found")

    # Load and resample audio to 16 kHz mono
    audio, _ = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    audio = audio.astype(np.float32)

    if len(audio) == 0:
        raise ValueError("Audio file is empty")

    duration = len(audio) / SAMPLE_RATE

    # Basic audio information
    rms_energy = librosa.feature.rms(y=audio)
    average_energy = float(np.mean(rms_energy))

    session = get_audio_session()

    window_samples = WINDOW_SECONDS * SAMPLE_RATE
    intervals = []

    fake_scores = []
    real_scores = []

    # Analyze audio in separate 4-second windows
    for start in range(0, len(audio), window_samples):

        end = min(start + window_samples, len(audio))

        segment = audio[start:end]

        # Repeat-pad the final short segment
        if len(segment) < window_samples:
            repeats = int(np.ceil(window_samples / len(segment)))
            segment = np.tile(segment, repeats)[:window_samples]

        prediction = predict_audio_window(
            session,
            segment
        )

        fake_score = prediction["fake_probability"]
        real_score = prediction["real_probability"]

        fake_scores.append(fake_score)
        real_scores.append(real_score)

        intervals.append({
            "start_seconds": round(start / SAMPLE_RATE, 2),
            "end_seconds": round(end / SAMPLE_RATE, 2),
            "fake_probability": round(fake_score * 100, 2),
            "real_probability": round(real_score * 100, 2),
            "model_prediction": (
                "AI_GENERATED"
                if fake_score >= 0.50
                else "LIKELY_REAL"
            )
        })

    average_fake = float(np.mean(fake_scores))
    average_real = float(np.mean(real_scores))

    overall_prediction = (
        "AI_GENERATED"
        if average_fake >= 0.50
        else "LIKELY_REAL"
    )

    return {
        "processing_status": "success",

        "detection_status": "completed",

        "audio_information": {
            "duration_seconds": round(duration, 2),
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "average_energy": round(average_energy, 5)
        },

        "ai_detection": {
            "model": MODEL_ID,
            "prediction": overall_prediction,
            "ai_generated_score": round(average_fake * 100, 2),
            "real_audio_score": round(average_real * 100, 2),
            "interpretation": (
                "The model detected patterns more consistent "
                "with AI-generated speech."
                if average_fake >= 0.50
                else
                "The model detected patterns more consistent "
                "with real speech."
            ),
            "warning": (
                "This is a model estimate, not proof. Results can "
                "vary with recording quality, background noise, "
                "audio compression and unfamiliar voice generators."
            )
        },

        "audio_intervals": intervals,

        "evidence_localization": {
            "method": "Four-second audio window analysis",
            "regions": intervals
        },

        "message": "Audio analysis completed."
    }
