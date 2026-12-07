"""LocalAI backend that sings new lyrics on the melody of an existing vocal.

Transcribing a vocal finds its notes: each segment is one sung line, and the text is JSON, a list of lines with the
syllables each one needs and its notes.

AudioTransform takes the original vocal as the audio and `params[lyrics]`, one line of lyrics per sung line, and
returns the new vocal. `params[lines]` is the JSON from the transcription, so that the lyrics meet the notes they were
written for; without it we find the notes again. With a reference, the vocal gets the timbre of that voice.
Lyrics that do not fit are an error that names the lines.

The model folder holds `game/`, the ONNX release of https://github.com/openvpi/GAME, and `voice/`, a DiffSinger
voicebank for OpenUtau with Portuguese phonemes. The model options `converter` and `url` name the LocalAI model that
converts voices and where LocalAI listens.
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
from lyrics import LyricsError, set_lyrics
from score import SAMPLE_RATE, NoteFinder, clear_melody, from_json, syllables, to_json
from timbre import Converter, fuse, give_timbre, praat_pitch
from voicebank import Voicebank

LANGUAGE = "pt"
PEAK_LEVEL = 0.95
NANOSECONDS = 1_000_000_000


def load(path: str) -> np.ndarray:
    return librosa.load(path, sr=SAMPLE_RATE, mono=True)[0]


class BackendServicer(backend_pb2_grpc.BackendServicer):
    def __init__(self) -> None:
        self.finder: NoteFinder | None = None
        self.voice: Voicebank | None = None
        self.converter: Converter | None = None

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
        self.converter = Converter(
            options.get("url", "http://127.0.0.1:8080"), options.get("converter", "audio-cpp-seedvc-singing")
        )
        print(f"[parody-singer] singing on {self.voice.acoustic.get_providers()[0]}", file=sys.stderr)
        return backend_pb2.Result(success=True, message="the voice is ready")

    def AudioTranscription(self, request, context):
        if self.finder is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "the model is not loaded")
        audio = load(request.dst)
        lines = self.finder.lines(audio)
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
            segments=segments, text=json.dumps(to_json(lines)), duration=len(audio) / SAMPLE_RATE
        )

    def AudioTransform(self, request, context):
        if self.finder is None or self.voice is None or self.converter is None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "the model is not loaded")
        params = dict(request.params)
        original = load(request.audio_path)
        try:
            lines = from_json(json.loads(params["lines"])) if "lines" in params else self.finder.lines(original)
            set_lyrics(params["lyrics"], lines, LANGUAGE)
        except (json.JSONDecodeError, KeyError, TypeError, LyricsError) as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"cannot sing these lyrics: {error}")
        notes = [note for line in lines for note in line]
        melody = clear_melody(original, notes, praat_pitch)
        vocal, phones = self.voice.sing(lines, melody, len(original))
        if request.reference_path:
            try:
                takes = give_timbre(vocal, lines, load(request.reference_path), self.converter)
            except requests.RequestException as error:
                context.abort(grpc.StatusCode.UNAVAILABLE, f"could not convert the voice: {error}")
            vocal = fuse(vocal, takes, phones, self.voice.vocode)
        soundfile.write(request.dst, vocal / max(1.0, np.abs(vocal).max() / PEAK_LEVEL), SAMPLE_RATE)
        return backend_pb2.AudioTransformResult(
            dst=request.dst,
            sample_rate=SAMPLE_RATE,
            samples=len(vocal),
            reference_provided=bool(request.reference_path),
        )

    def Free(self, request, context):
        self.finder = self.voice = self.converter = None
        gc.collect()
        return backend_pb2.Result(success=True)


if __name__ == "__main__":
    run(BackendServicer(), "parody-singer")
