"""LocalAI backend for Fish Audio Drama 3 text to speech.

LoadModel starts SGLang-Omni's server on the model folder, sized to fill one 24 GB card, with decode CUDA graphs.
One request to that server stops at about 20 seconds of audio, so TTS speaks the text line by line, splits long
lines into beats of at most 180 characters, and joins the takes.

`voice` names reference voices from the model folder's `voices/`, separated by commas: each is `<name>.wav` with
its transcript in `<name>.txt`. The Nth voice speaks the lines that start with `<|speaker:N|>`. Without a voice the
model picks one per speaker. Requests may set `params` temperature, top_p and top_k.
"""

import atexit
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.request

import backend_pb2
import backend_pb2_grpc
import grpc
import numpy as np
import soundfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "common"))
from grpc_server import run

MAX_CHUNK_CHARS = 180
GAP_SECONDS = 0.2
STARTUP_SECONDS = 900
REQUEST_SECONDS = 900
STOP_SECONDS = 30
SAMPLING_PARAMS = {"temperature": float, "top_p": float, "top_k": int}
SPEAKER_TAG = re.compile(r"\s*(<\|speaker:\d+\|>)\s*")
BEAT_BREAK = re.compile(r"\s+(?=\[)|(?<=[.!?])\s+")
# With CUDA graphs on, a request of 512 frames overruns the vocoder's frame budget.
SERVE_FLAGS = (
    "--tts_engine.gpu_memory_fraction=0.86",
    "--vocoder.gpu_memory_fraction=0.09",
    "--tts_engine.factory.max_running_requests=1",
    "--tts_engine.factory.max_new_tokens=448",
    "--tts_engine.engine.cuda_graph_backend_prefill=disabled",
    "--tts_engine.engine.cuda_graph_max_bs=1",
    "--vocoder.factory.non_streaming_cuda_graph_max_frames=0",
    "--vocoder.factory.stream_slot_count=2",
    "--vocoder.factory.max_stream_batch_size=1",
    "--vocoder.factory.window_cuda_graphs=false",
    "--preprocessing.factory.device=cpu",
    "--preprocessing.factory.reference_encode_dtype=float32",
    "--preprocessing.total_reserve_bytes=67108864",
)


def pack(beats: list[str]) -> list[str]:
    chunks: list[str] = []
    for beat in beats:
        if chunks and len(chunks[-1]) + len(beat) < MAX_CHUNK_CHARS:
            chunks[-1] = f"{chunks[-1]} {beat}"
        else:
            chunks.append(beat)
    return chunks


def split_into_chunks(text: str) -> list[str]:
    """Each chunk keeps the speaker tag of its line, so a split line stays with its voice."""
    chunks = []
    for line in text.splitlines():
        tag = SPEAKER_TAG.match(line)
        prefix = f"{tag.group(1)} " if tag else ""
        body = line[tag.end() :] if tag else line
        beats = [beat for beat in BEAT_BREAK.split(body.strip()) if beat]
        chunks += [prefix + chunk for chunk in pack(beats)]
    return chunks


def references(voices_dir: str, voice: str) -> list[dict[str, str]]:
    found = []
    for index, name in enumerate(part.strip() for part in voice.split(",") if part.strip()):
        if os.path.basename(name) != name:
            raise ValueError(f"voice {name!r} is not a name")
        with open(os.path.join(voices_dir, f"{name}.txt"), encoding="utf-8") as transcript:
            text = transcript.read().strip()
        found.append({"audio_path": os.path.join(voices_dir, f"{name}.wav"), "text": f"<|speaker:{index}|> {text}"})
    return found


def sampling(params) -> dict[str, float | int]:
    return {name: cast(params[name]) for name, cast in SAMPLING_PARAMS.items() if name in params}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Server:
    """SGLang-Omni's server, with its stage processes in one process group that stops with this backend."""

    def __init__(self, model_dir: str) -> None:
        self.url = f"http://127.0.0.1:{free_port()}"
        command = [
            "setpriv",
            "--pdeathsig=TERM",
            os.path.join(os.path.dirname(sys.executable), "sgl-omni"),
            "serve",
            f"--model-path={model_dir}",
            f"--port={self.url.rsplit(':', 1)[1]}",
            "--host=127.0.0.1",
            f"--vocoder.factory.codec_path={os.path.join(model_dir, 'codec.pth')}",
            *SERVE_FLAGS,
        ]
        environment = os.environ | {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            # SGLang compiles its int4 kernels on first start with the CUDA 13 toolkit that torch's wheels bring.
            "CUDA_HOME": os.path.join(sysconfig.get_paths()["purelib"], "nvidia", "cu13"),
            # The model folder keeps the compiled kernels across backend upgrades.
            "SGLANG_JIT_CACHE_DIR": os.path.join(model_dir, "cache", "sglang"),
            "TRITON_CACHE_DIR": os.path.join(model_dir, "cache", "triton"),
        }
        self.process = subprocess.Popen(command, env=environment, start_new_session=True)
        atexit.register(self.stop)
        self.wait_until_healthy()

    def wait_until_healthy(self) -> None:
        deadline = time.monotonic() + STARTUP_SECONDS
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"SGLang-Omni exited with code {self.process.returncode} while starting")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=5) as answer:
                    if json.load(answer).get("status") == "healthy":
                        return
            except OSError:
                pass
            time.sleep(2)
        self.stop()
        raise RuntimeError(f"SGLang-Omni was not healthy after {STARTUP_SECONDS} s")

    def speak(self, text: str, voices: list[dict[str, str]], options: dict[str, float | int]) -> tuple[np.ndarray, int]:
        request = urllib.request.Request(
            f"{self.url}/v1/audio/speech",
            data=json.dumps({"input": text, "references": voices, **options}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_SECONDS) as answer:
                return soundfile.read(io.BytesIO(answer.read()), dtype="int16")
        except urllib.error.HTTPError as error:
            raise ValueError(f"SGLang-Omni answered {error.code}: {error.read().decode()[:500]}") from error

    def stop(self) -> None:
        if self.process.poll() is not None:
            return
        os.killpg(self.process.pid, signal.SIGTERM)
        try:
            self.process.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)


class BackendServicer(backend_pb2_grpc.BackendServicer):
    def __init__(self) -> None:
        self.server: Server | None = None
        self.voices_dir = ""

    def Health(self, request, context):
        return backend_pb2.Reply(message=b"OK")

    def LoadModel(self, request, context):
        model_dir = request.ModelFile or os.path.join(request.ModelPath, request.Model)
        self.voices_dir = os.path.join(model_dir, "voices")
        try:
            self.server = Server(model_dir)
        except (OSError, RuntimeError) as error:
            return backend_pb2.Result(success=False, message=f"could not start Drama 3: {error}")
        return backend_pb2.Result(success=True, message="Drama 3 loaded")

    def TTS(self, request, context):
        if self.server is None:
            context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
            return backend_pb2.Result(success=False, message="no model loaded")
        try:
            voices = references(self.voices_dir, request.voice)
            options = sampling(request.params)
            takes = [self.server.speak(chunk, voices, options) for chunk in split_into_chunks(request.text)]
        except (OSError, ValueError) as error:
            return backend_pb2.Result(success=False, message=str(error))
        if not takes:
            return backend_pb2.Result(success=False, message="no text to speak")
        sample_rate = takes[0][1]
        gap = np.zeros(int(sample_rate * GAP_SECONDS), dtype=np.int16)
        soundfile.write(request.dst, np.concatenate([part for audio, _ in takes for part in (audio, gap)]), sample_rate)
        return backend_pb2.Result(success=True, message=request.dst)

    def Free(self, request, context):
        if self.server is not None:
            self.server.stop()
            self.server = None
        return backend_pb2.Result(success=True)


if __name__ == "__main__":
    run(BackendServicer(), "drama3")
