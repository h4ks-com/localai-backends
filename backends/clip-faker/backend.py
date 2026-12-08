"""LocalAI backend that puts something absurd into a clip of real footage, and leaves the people in it real.

LocalAI has no calls for the first two steps, so we answer Predict: the last chat message is JSON and so is the reply.

`{"look": {"url": "http://...", "start": 97}}` finds the first part of the clip where the camera stays still, and
returns the job's name, what people say, a good second `at` for the joke to start, how early and late it can be, and
the picture of that moment.

`{"picture": {"job": "...", "at": 6.0, "area": "right", "name": "fish", "prompt": "..."}}` draws a joke into that
picture. The area is left, center or right for a sharp joke in the background, or whole. `source` names an earlier
picture to draw on.

GenerateVideo takes JSON as its prompt too: the job, `at` and `area`, `steps` and `sounds`. Each step names the picture
it moves to and describes the `motion`, and may have the `edit` that draws the picture first. The picture `first` is
the real one. Each sound has a description as `sound`, the seconds after the joke starts as `at`, and its `seconds`.

The model options `picture`, `video`, `people`, `speech` and `sound` name the LocalAI models that do the work, and
`url` says where LocalAI listens.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))

import backend_pb2
import backend_pb2_grpc
import cv2
import grpc
import requests
from grpc_server import run
from job import Jobs, Joke
from localai import LocalAI

MODELS = {
    "picture": "qwen-image-2.1",
    "video": "ltx-2.5-22b-distilled-ggml-q5_k_xl",
    "people": "rfdetr-cpp-seg-medium",
    "speech": "whisper-large-v3-turbo",
    "sound": "audio-cpp-stable-audio-sfx",
}
THREADS = 4


class BackendServicer(backend_pb2_grpc.BackendServicer):
    def __init__(self) -> None:
        self.jobs: Jobs | None = None

    def Health(self, request, context):
        return backend_pb2.Reply(message=b"OK")

    def LoadModel(self, request, context):
        options = dict(option.split(":", 1) for option in request.Options)
        models = {job: options.get(job, model) for job, model in MODELS.items()}
        folder = Path(request.ModelPath) / "clip-faker"
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            return backend_pb2.Result(success=False, message=f"could not make the folder {folder}: {error}")
        cv2.setNumThreads(THREADS)
        self.jobs = Jobs(folder, LocalAI(options.get("url", "http://127.0.0.1:8080"), models))
        return backend_pb2.Result(success=True, message="ready to fake clips")

    def Predict(self, request, context):
        message = request.Messages[-1].content if request.Messages else request.Prompt

        def answer(jobs: Jobs) -> dict:
            asked = json.loads(message)
            if "look" in asked:
                return jobs.look(asked["look"]["url"], float(asked["look"]["start"]))
            wanted = asked["picture"]
            return jobs.picture(joke(wanted), wanted["name"], wanted["prompt"], wanted.get("source", ""))

        return backend_pb2.Reply(message=json.dumps(self.work(context, answer)).encode())

    def GenerateVideo(self, request, context):
        def make(jobs: Jobs) -> None:
            plan = json.loads(request.prompt)
            jobs.video(joke(plan), plan["steps"], plan.get("sounds", []), Path(request.dst))

        self.work(context, make)
        return backend_pb2.Result(success=True, message=request.dst)

    def work(self, context, task):
        if self.jobs is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "the model is not loaded")
        try:
            return task(self.jobs)
        except (KeyError, TypeError, ValueError) as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"cannot fake this clip: {error}")
        except requests.RequestException as error:
            context.abort(grpc.StatusCode.UNAVAILABLE, f"a model failed: {error}")


def joke(asked: dict) -> Joke:
    return Joke(asked["job"], float(asked["at"]), asked["area"], int(asked.get("seed", 7)))


if __name__ == "__main__":
    run(BackendServicer(), "clip-faker")
