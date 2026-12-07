"""LocalAI backend that sings new lyrics on a song, over its own instrumental.

Both calls take a song and optionally the part of it to use, as seconds like `45.5-76.5`.

Transcribing finds the notes the singer sings: each segment is one sung line, and the text is JSON, a list of lines
with the syllables each one needs and its notes. The prompt names the part.

AudioTransform returns the part with `params[lyrics]` sung in it, one line of lyrics per sung line. `params[lines]` is
the JSON from the transcription, so that the lyrics meet the notes they were written for; without it we find the notes
again. `params[part]` names the part. The voicebank sings unless `params[voice]` is `original`, which gives it the
timbre of the song's singer, or there is a reference, which gives it the timbre of that voice. Lyrics that do not fit
are an error that names the lines.

The model folder holds `game/`, the ONNX release of https://github.com/openvpi/GAME, and `voice/`, a DiffSinger
voicebank for OpenUtau with Portuguese phonemes. The model options `separator` and `converter` name the LocalAI models
that isolate a singer and convert voices, and `url` says where LocalAI listens.
"""

import gc
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))

import backend_pb2
import backend_pb2_grpc
import grpc
import librosa
import numpy as np
import onnxruntime
import requests
import soundfile
from grpc_server import run
from localai import LocalAI
from lyrics import set_lyrics
from mix import mix, separate
from score import SAMPLE_RATE, Note, NoteFinder, clear_melody, from_json, syllables, to_json
from timbre import Converter, fuse, give_timbre, praat_pitch
from voicebank import Voicebank

LANGUAGE = "pt"
ORIGINAL = "original"
NANOSECONDS = 1_000_000_000


def load_part(path: str, part: str) -> np.ndarray:
    """The part of a song, in stereo."""
    start, end = (float(seconds) for seconds in part.split("-")) if part else (0.0, None)
    audio = librosa.load(path, sr=SAMPLE_RATE, mono=False, offset=start, duration=end and end - start)[0]
    return np.broadcast_to(audio, (2, audio.shape[-1])) if audio.ndim == 1 else audio


class BackendServicer(backend_pb2_grpc.BackendServicer):
    def __init__(self) -> None:
        self.finder: NoteFinder | None = None
        self.voice: Voicebank | None = None
        self.converter: Converter | None = None
        self.localai = LocalAI("")
        self.separator = ""

    def Health(self, request, context):
        return backend_pb2.Reply(message=b"OK")

    def LoadModel(self, request, context):
        folder = os.path.dirname(os.path.dirname(request.ModelFile or os.path.join(request.ModelPath, request.Model)))
        options = dict(option.split(":", 1) for option in request.Options)
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            onnxruntime.preload_dlls()
        try:
            self.finder = NoteFinder(os.path.join(folder, "game"))
            self.voice = Voicebank(os.path.join(folder, "voice"), LANGUAGE, options.get("speaker"))
        except (OSError, KeyError, RuntimeError, onnxruntime.capi.onnxruntime_pybind11_state.NoSuchFile) as error:
            return backend_pb2.Result(success=False, message=f"could not load the voice from {folder}: {error}")
        self.localai = LocalAI(options.get("url", "http://127.0.0.1:8080"))
        self.converter = Converter(self.localai, options.get("converter", "audio-cpp-seedvc-singing"))
        self.separator = options.get("separator", "audio-cpp-bs-roformer")
        print(f"[parody-singer] singing on {self.voice.acoustic.get_providers()[0]}", file=sys.stderr)
        return backend_pb2.Result(success=True, message="the voice is ready")

    def AudioTranscription(self, request, context):
        if self.finder is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "the model is not loaded")
        try:
            singer, _ = separate(load_part(request.dst, request.prompt), self.localai, self.separator)
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"the part must be seconds like 45.5-76.5: {error}")
        except requests.RequestException as error:
            context.abort(grpc.StatusCode.UNAVAILABLE, f"could not isolate the singer: {error}")
        lines = self.finder.lines(singer)
        segments = [
            backend_pb2.TranscriptSegment(
                id=i,
                start=int(line[0].start * NANOSECONDS),
                end=int(line[-1].end * NANOSECONDS),
                text=f"{syllables(line)} syllables",
            )
            for i, line in enumerate(lines)
        ]
        return backend_pb2.TranscriptResult(
            segments=segments, text=json.dumps(to_json(lines)), duration=len(singer) / SAMPLE_RATE
        )

    def AudioTransform(self, request, context):
        if self.finder is None or self.voice is None or self.converter is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "the model is not loaded")
        params = dict(request.params)
        try:
            lines = from_json(json.loads(params["lines"])) if "lines" in params else None
            if lines:
                set_lyrics(params["lyrics"], lines, LANGUAGE)
            song = load_part(request.audio_path, params.get("part", ""))
            singer, instrumental = separate(song, self.localai, self.separator)
            if not lines:
                lines = self.finder.lines(singer)
                set_lyrics(params["lyrics"], lines, LANGUAGE)
            vocal = self.sing(lines, singer, self.reference(request, params, singer))
        except (KeyError, TypeError, ValueError) as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"cannot sing these lyrics: {error}")
        except requests.RequestException as error:
            context.abort(grpc.StatusCode.UNAVAILABLE, f"could not isolate or convert a voice: {error}")
        finished = mix(instrumental, vocal, singer)
        soundfile.write(request.dst, finished.T, SAMPLE_RATE)
        return backend_pb2.AudioTransformResult(
            dst=request.dst,
            sample_rate=SAMPLE_RATE,
            samples=finished.shape[-1],
            reference_provided=bool(request.reference_path),
        )

    def reference(self, request, params: dict[str, str], singer: np.ndarray) -> np.ndarray | None:
        if request.reference_path:
            return librosa.load(request.reference_path, sr=SAMPLE_RATE)[0]
        return singer if params.get("voice") == ORIGINAL else None

    def sing(self, lines: list[list[Note]], singer: np.ndarray, reference: np.ndarray | None) -> np.ndarray:
        melody = clear_melody(singer, [note for line in lines for note in line], praat_pitch)
        vocal, phones = self.voice.sing(lines, melody, len(singer))
        if reference is None:
            return vocal
        return fuse(vocal, give_timbre(vocal, lines, reference, self.converter), phones, self.voice.vocode)

    def Free(self, request, context):
        self.finder = self.voice = self.converter = None
        gc.collect()
        return backend_pb2.Result(success=True)


if __name__ == "__main__":
    run(BackendServicer(), "parody-singer")
