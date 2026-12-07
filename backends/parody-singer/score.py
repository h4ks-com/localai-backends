"""Finds the notes of a sung line with GAME, which also tells how many syllables new lyrics for it need."""

import os
from dataclasses import asdict, dataclass, field

import librosa
import numpy as np
import onnxruntime

SAMPLE_RATE = 44100
FRAMES_PER_SECOND = 100
FRAME_SAMPLES = SAMPLE_RATE // FRAMES_PER_SECOND
# By default every model keeps several times the GPU memory it uses.
PROVIDERS = {
    "CUDAExecutionProvider": {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": "0"},
    "CPUExecutionProvider": {},
}
GAME_STEPS = 8
GAME_RUNS = 15
GAME_THRESHOLD = 0.2
GAME_RADIUS = 2
LOUD_DB = 26
SILENT_TAIL_SECONDS = 0.15
TOUCHING_SECONDS = 0.03
SHORT_NOTE_SECONDS = 0.12
SHORTEST_NOTE_SECONDS = 0.06
SAME_NOTE_SEMITONES = 2
HELD_NOTE_SECONDS = 0.4
LINE_GAP_SECONDS = 0.15
LAST_NOTE_SECONDS = 1.0
BREATH_SECONDS = 0.16
CLEAR_STRENGTH = 0.75
CLEAR_SLOPE = 0.45
CLEAR_DISTANCE = 2.6
CLEAR_FRAMES = 6


@dataclass
class Note:
    start: float
    length: float
    pitch: int
    slur: bool = False
    phonemes: list[str] = field(default_factory=list)

    @property
    def end(self) -> float:
        return self.start + self.length


def session(path: str) -> onnxruntime.InferenceSession:
    available = onnxruntime.get_available_providers()
    providers = [(name, options) for name, options in PROVIDERS.items() if name in available]
    return onnxruntime.InferenceSession(path, providers=providers)


def loud_frames(audio: np.ndarray) -> np.ndarray:
    level = librosa.amplitude_to_db(librosa.feature.rms(y=audio, frame_length=1024, hop_length=FRAME_SAMPLES)[0])
    return level > np.percentile(level, 95) - LOUD_DB


class NoteFinder:
    """GAME, https://github.com/openvpi/GAME, as its release's ONNX files."""

    def __init__(self, folder: str) -> None:
        self.models = {
            name: session(os.path.join(folder, f"{name}.onnx"))
            for name in ("encoder", "segmenter", "estimator", "bd2dur")
        }

    def boundaries(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Where one note ends and the next starts. The model guesses at random, so every run differs a little."""
        nothing = np.zeros(mask.shape, bool)
        found = nothing
        for step in range(GAME_STEPS):
            found = self.models["segmenter"].run(
                None,
                {
                    "x_seg": features,
                    "language": np.array([0], np.int64),
                    "known_boundaries": nothing,
                    "prev_boundaries": found,
                    "t": np.array([step / GAME_STEPS], np.float32),
                    "maskT": mask,
                    "threshold": np.array(GAME_THRESHOLD, np.float32),
                    "radius": np.array(GAME_RADIUS, np.int64),
                },
            )[0]
        return found

    def heard(self, audio: np.ndarray) -> list[Note]:
        threshold = np.array(GAME_THRESHOLD, np.float32)
        features, pitches, mask = self.models["encoder"].run(
            None,
            {
                "waveform": audio[None].astype(np.float32),
                "duration": np.array([len(audio) / SAMPLE_RATE], np.float32),
            },
        )
        boundaries = most_typical([self.boundaries(features, mask) for _ in range(GAME_RUNS)])
        lengths, note_mask = self.models["bd2dur"].run(None, {"boundaries": boundaries, "maskT": mask})
        sung, pitch = self.models["estimator"].run(
            None,
            {
                "x_est": pitches,
                "boundaries": boundaries,
                "maskT": mask,
                "maskN": note_mask,
                "threshold": threshold,
            },
        )
        starts = np.concatenate([[0], np.cumsum(lengths[0])])
        return [
            Note(float(starts[i]), float(lengths[0][i]), round(float(pitch[0][i])))
            for i in range(len(lengths[0]))
            if sung[0][i] and note_mask[0][i]
        ]

    def lines(self, audio: np.ndarray) -> list[list[Note]]:
        return split_lines(clean(self.heard(audio), loud_frames(audio)))


def most_typical(runs: list[np.ndarray]) -> np.ndarray:
    """The run whose boundaries agree most with those of the other runs, give or take a few frames."""
    blurred = np.array([np.convolve(run[0].astype(float), np.bartlett(9), "same") for run in runs])
    blurred /= np.linalg.norm(blurred, axis=1, keepdims=True) + 1e-9
    return runs[int(np.argmax((blurred @ blurred.T).sum(1)))]


def clean(heard: list[Note], loud: np.ndarray) -> list[Note]:
    """Ends notes where the voice stops, joins fragments to their neighbours and marks held notes as slurs."""
    notes: list[Note] = []
    for note in heard:
        sounding = np.where(loud[int(note.start * FRAMES_PER_SECOND) : int(note.end * FRAMES_PER_SECOND)])[0]
        if not len(sounding):
            continue
        stop = float(sounding[-1]) / FRAMES_PER_SECOND
        if note.length - stop > SILENT_TAIL_SECONDS:
            note.length = stop + 0.05
        before = notes[-1] if notes and note.start - notes[-1].end < TOUCHING_SECONDS else None
        if before and fragment(before, note):
            before.pitch = max(before, note, key=lambda n: n.length).pitch
            before.length = note.end - before.start
        elif note.length >= SHORTEST_NOTE_SECONDS:
            note.slur = bool(before and before.length >= HELD_NOTE_SECONDS and abs(before.pitch - note.pitch) <= 1)
            notes.append(note)
    return notes


def fragment(before: Note, note: Note) -> bool:
    close = abs(before.pitch - note.pitch) <= SAME_NOTE_SEMITONES
    return close and min(before.length, note.length) < SHORT_NOTE_SECONDS


def split_lines(notes: list[Note]) -> list[list[Note]]:
    lines: list[list[Note]] = []
    for note in notes:
        last = lines[-1][-1] if lines else None
        if last is None or note.start - last.end > LINE_GAP_SECONDS:
            lines.append([note])
        elif last.length >= LAST_NOTE_SECONDS and not note.slur:
            # A note held this long ends the line, and the singer needs a breath before the next one.
            last.length = note.start - last.start - BREATH_SECONDS
            lines.append([note])
        else:
            lines[-1].append(note)
    return lines


def syllables(line: list[Note]) -> int:
    return sum(not note.slur for note in line)


def to_json(lines: list[list[Note]]) -> list[dict]:
    keys = ("start", "length", "pitch", "slur")
    return [
        {
            "syllables": syllables(line),
            "start": round(line[0].start, 3),
            "end": round(line[-1].end, 3),
            "notes": [{key: round(value, 3) for key, value in asdict(note).items() if key in keys} for note in line],
        }
        for line in lines
    ]


def from_json(lines: list[dict]) -> list[list[Note]]:
    return [
        [
            Note(float(note["start"]), float(note["length"]), int(note["pitch"]), bool(note.get("slur", False)))
            for note in line["notes"]
        ]
        for line in lines
    ]


def clear_melody(audio: np.ndarray, notes: list[Note], pitch_track) -> np.ndarray:
    """The original's pitch every 10 ms where its singer holds a clear note, NaN elsewhere. Their consonants and
    slides would make the new words dive and gargle."""
    loud = loud_frames(audio)
    count = len(loud)
    midi, strength = pitch_track(audio, count)
    smooth = np.array([np.nanmedian(w) if np.isfinite(w).any() else np.nan for w in windows(midi, 2)])
    distance = np.full(count, np.inf)
    for note in notes:
        part = slice(
            max(0, int((note.start - 0.1) * FRAMES_PER_SECOND)), max(0, int((note.end + 0.1) * FRAMES_PER_SECOND))
        )
        distance[part] = np.fmin(distance[part], np.abs(midi[part] - note.pitch))
    slope = np.nan_to_num(np.abs(np.gradient(smooth)), nan=np.inf)
    clear = loud & (strength > CLEAR_STRENGTH) & (slope < CLEAR_SLOPE) & (distance < CLEAR_DISTANCE)
    return np.where(long_runs(np.convolve(clear, np.ones(3), "same") == 3, CLEAR_FRAMES), smooth, np.nan)  # noqa: PLR2004


def windows(values: np.ndarray, radius: int) -> list[np.ndarray]:
    return [values[max(0, i - radius) : i + radius + 1] for i in range(len(values))]


def long_runs(mask: np.ndarray, shortest: int) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    kept = np.zeros(len(mask), bool)
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        kept[start:end] = end - start >= shortest
    return kept
