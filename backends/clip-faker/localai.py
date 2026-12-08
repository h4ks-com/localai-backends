"""Runs other LocalAI models from inside this one."""

import base64
import io

import cv2
import numpy as np
import requests

TIMEOUT_SECONDS = 1200
PEOPLE_CONFIDENCE = 0.4
HALF = 127


def png(picture: np.ndarray) -> str:
    return base64.b64encode(cv2.imencode(".png", picture)[1]).decode()


def jpeg(picture: np.ndarray) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", picture)[1]).decode()


def decode(data: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), flags)
    if picture is None:
        raise ValueError("LocalAI answered with a picture we cannot read")
    return picture


class LocalAI:
    def __init__(self, url: str, models: dict[str, str]) -> None:
        self.url = url
        self.models = models

    def post(self, path: str, **options) -> requests.Response:
        answer = requests.post(f"{self.url}/{path}", timeout=TIMEOUT_SECONDS, **options)
        answer.raise_for_status()
        return answer

    def unload(self, job: str) -> None:
        """Frees the memory of a model we are done with, so that the next one fits."""
        requests.post(f"{self.url}/backend/shutdown", json={"model": self.models[job]}, timeout=60)

    def edit(self, picture: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        height, width = picture.shape[:2]
        body = {
            "model": self.models["picture"],
            "prompt": prompt,
            "size": f"{width}x{height}",
            "seed": seed,
            "response_format": "b64_json",
            "ref_images": [png(picture)],
        }
        edited = decode(self.post("v1/images/generations", json=body).json()["data"][0]["b64_json"])
        return cv2.resize(edited, (width, height), interpolation=cv2.INTER_AREA)

    def animate(self, first: np.ndarray, last: np.ndarray, prompt: str, frames: int, seed: int) -> bytes:
        """An MP4 that moves from the first picture to the last one."""
        height, width = first.shape[:2]
        body = {
            "model": self.models["video"],
            "prompt": prompt,
            "start_image": png(first),
            "end_image": png(last),
            "width": width,
            "height": height,
            "num_frames": frames,
            "fps": 24,
            "seed": seed,
            "response_format": "b64_json",
        }
        return base64.b64decode(self.post("video", json=body).json()["data"][0]["b64_json"])

    def people(self, picture: np.ndarray) -> list[np.ndarray]:
        """The silhouette of each person in the picture."""
        body = {"model": self.models["people"], "image": jpeg(picture), "threshold": PEOPLE_CONFIDENCE}
        found = self.post("v1/detection", json=body).json().get("detections") or []
        masks = [decode(x["mask"], cv2.IMREAD_GRAYSCALE) for x in found if x["class_name"] == "person"]
        return [cv2.resize(mask, picture.shape[1::-1]) > HALF for mask in masks]

    def speech(self, wav: bytes) -> list[dict]:
        """What is said, as lines with a start and an end in seconds."""
        answer = self.post(
            "v1/audio/transcriptions",
            data={"model": self.models["speech"], "response_format": "verbose_json"},
            files={"file": ("clip.wav", io.BytesIO(wav))},
        )
        return [
            {"start": round(line["start"], 2), "end": round(line["end"], 2), "text": line["text"].strip()}
            for line in answer.json().get("segments") or []
        ]

    def sound(self, description: str, seconds: float) -> bytes:
        body = {"model_id": self.models["sound"], "text": description, "duration_seconds": seconds}
        return self.post("v1/sound-generation", json=body).content
