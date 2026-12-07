"""Runs other LocalAI models from inside this one."""

import io

import librosa
import numpy as np
import requests
import soundfile
from score import SAMPLE_RATE

TIMEOUT_SECONDS = 300


def wav(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, audio.T, SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


class LocalAI:
    def __init__(self, url: str) -> None:
        self.url = url

    def transform(self, model: str, settings: dict[str, str], **audio: np.ndarray) -> np.ndarray:
        """The model's answer on /audio/transform, with a row for each channel when it has several."""
        answer = requests.post(
            f"{self.url}/audio/transform",
            data={"model": model, **{f"params[{key}]": value for key, value in settings.items()}},
            files={name: (f"{name}.wav", wav(sound)) for name, sound in audio.items()},
            timeout=TIMEOUT_SECONDS,
        )
        answer.raise_for_status()
        return librosa.load(io.BytesIO(answer.content), sr=SAMPLE_RATE, mono=False)[0]
