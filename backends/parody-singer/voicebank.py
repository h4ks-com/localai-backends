"""Sings notes with a DiffSinger voicebank made for OpenUtau, chaining its ONNX models the way OpenUtau does:
durations, pitch, sound, vocoder."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from score import FRAMES_PER_SECOND, Note, session

SAMPLE_RATE = 44100
HOP = 512
FRAME = HOP / SAMPLE_RATE
EDGE_FRAMES = 8
LEAD_IN_SECONDS = 0.5
PITCH_STEPS = 10
SOUND_STEPS = 50
MELODY_REACH_SECONDS = 0.25
MELODY_FADE_SECONDS = 0.2
REST = "SP"


@dataclass
class Phone:
    name: str
    start: float
    end: float


@dataclass
class Group:
    """The phonemes that start at one moment: a vowel, what follows it, and the next syllable's consonants."""

    start: float
    pitch: int
    phonemes: list[str]


def run(model, inputs: dict) -> list[np.ndarray]:
    names = {item.name for item in model.get_inputs()}
    missing = names - inputs.keys()
    if missing:
        raise RuntimeError(f"the voicebank needs inputs we do not build: {sorted(missing)}")
    return model.run(None, {name: value for name, value in inputs.items() if name in names})


def to_frames(seconds: list[float]) -> np.ndarray:
    ends = np.round(np.cumsum(seconds) / FRAME + 0.5).astype(np.int64)
    return np.diff(np.concatenate([[0], ends]))


def fit_sum(frames: np.ndarray, total: int) -> np.ndarray:
    """Takes a rounding difference off the end."""
    fitted = frames.copy()
    fitted[-1] += total - fitted.sum()
    for i in range(len(fitted) - 1, 0, -1):
        if fitted[i] < 0:
            fitted[i - 1] += fitted[i]
            fitted[i] = 0
    return fitted


class Part:
    """One model folder of the voicebank."""

    def __init__(self, folder: Path, speaker: str | None) -> None:
        self.folder = folder
        self.config = yaml.safe_load((folder / "dsconfig.yaml").read_text())
        self.tokens = json.loads(self.path("phonemes").read_text())
        self.languages = json.loads(self.path("languages").read_text())
        speakers = self.config["speakers"]
        chosen = next((name for name in speakers if Path(name).name == speaker), speakers[0])
        self.speaker = np.fromfile(folder / f"{chosen}.emb", dtype="<f4")

    def path(self, key: str) -> Path:
        return self.folder / self.config[key]

    def session(self, key: str):
        return session(str(self.path(key)))

    def inputs(self, phonemes: list[str]) -> dict[str, np.ndarray]:
        return {
            "tokens": np.array([[self.tokens[name] for name in phonemes]], np.int64),
            "languages": np.array([[self.languages.get(name.split("/")[0], 0) for name in phonemes]], np.int64),
        }

    def speakers(self, count: int) -> np.ndarray:
        return np.tile(self.speaker, (1, count, 1)).astype(np.float32)


class Voicebank:
    def __init__(self, folder: str, language: str, speaker: str | None = None) -> None:
        root = Path(folder)
        self.durations, self.pitches, self.sound = (Part(root / name, speaker) for name in ("dsdur", "dspitch", "."))
        self.duration_words, self.duration = self.durations.session("linguistic"), self.durations.session("dur")
        self.pitch_words, self.pitch = self.pitches.session("linguistic"), self.pitches.session("pitch")
        self.acoustic = self.sound.session("acoustic")
        vocoder = yaml.safe_load((root / "dsvocoder/vocoder.yaml").read_text())
        self.vocoder = session(str(root / "dsvocoder" / vocoder["model"]))
        symbols = yaml.safe_load((root / f"dsdur/dsdict-{language}.yaml").read_text())["symbols"]
        self.vowels = {symbol["symbol"] for symbol in symbols if symbol["type"] == "vowel"}

    def sing(self, lines: list[list[Note]], melody: np.ndarray, size: int) -> tuple[np.ndarray, list[Phone]]:
        """The vocal, and when each of its phonemes is sung. `melody` is a pitch every 10 ms, NaN where the voice
        sings its own."""
        out, sung = np.zeros(size, np.float32), []
        for line in lines:
            phones = self.phones(line)
            start, audio = self.render(phones, line, melody)
            at = round(start * SAMPLE_RATE)
            audio = audio[max(0, -at) : size - at]
            out[max(0, at) : max(0, at) + len(audio)] += audio
            sung += phones
        return out, sung

    def groups(self, line: list[Note]) -> list[Group]:
        groups = [Group(line[0].start - LEAD_IN_SECONDS, line[0].pitch, [REST])]
        for note in line:
            if note.slur:
                continue
            first = next((i for i, name in enumerate(note.phonemes) if name in self.vowels), 0)
            groups[-1].phonemes += note.phonemes[:first]
            groups.append(Group(note.start, note.pitch, note.phonemes[first:]))
        return groups

    def phones(self, line: list[Note]) -> list[Phone]:
        groups = self.groups(line)
        starts = [group.start for group in groups] + [line[-1].end]
        names = [name for group in groups for name in group.phonemes]
        encoded, mask = run(
            self.duration_words,
            {
                **self.durations.inputs(names),
                "word_div": np.array([[len(group.phonemes) for group in groups]], np.int64),
                "word_dur": to_frames(list(np.diff(starts)))[None],
            },
        )
        pitches = [group.pitch for group in groups for _ in group.phonemes]
        predicted = run(
            self.duration,
            {
                "encoder_out": encoded,
                "x_masks": mask,
                "ph_midi": np.array([pitches], np.int64),
                "spk_embed": self.durations.speakers(len(names)),
            },
        )[0][0].astype(float)
        # The consonants before the first note keep their own length. All others share the time between two vowels.
        ends, at = [], 1
        lead = predicted[1 : len(groups[0].phonemes)] * FRAME
        ends += list(starts[1] - lead.sum() + np.cumsum(lead))
        at += len(lead)
        for group, start, end in zip(groups[1:], starts[1:], starts[2:], strict=False):
            part = predicted[at : at + len(group.phonemes)]
            ends += list(start + np.cumsum(part) / part.sum() * (end - start))
            at += len(part)
        begins = [starts[1] - float(lead.sum()), *ends[:-1]]
        return [Phone(*phone) for phone in zip(names[1:], map(float, begins), map(float, ends), strict=True)]

    def render(self, phones: list[Phone], line: list[Note], melody: np.ndarray) -> tuple[float, np.ndarray]:
        edge = EDGE_FRAMES * FRAME
        names = [REST, *(phone.name for phone in phones), REST]
        lengths = to_frames([edge, *(phone.end - phone.start for phone in phones), edge])[None]
        start, total = phones[0].start - edge, int(lengths.sum())
        pitch = self.sung_pitch(names, lengths, line, start)
        hz = (440 * 2 ** ((follow(pitch, melody, start) - 69) / 12)).astype(np.float32)
        sound = run(
            self.acoustic,
            {
                **self.sound.inputs(names),
                "durations": lengths,
                "f0": hz,
                "gender": np.zeros((1, total), np.float32),
                "velocity": np.ones((1, total), np.float32),
                "spk_embed": self.sound.speakers(total),
                "steps": np.array(SOUND_STEPS, np.int64),
                "depth": np.array(self.sound.config.get("max_depth", 1.0), np.float32),
            },
        )[0]
        return start, self.vocode(sound, hz)

    def sung_pitch(self, names: list[str], lengths: np.ndarray, line: list[Note], start: float) -> np.ndarray:
        total = int(lengths.sum())
        vowels = [i for i, name in enumerate(names) if name in self.vowels]
        words = np.diff([0, *vowels, len(names) - 1, len(names)])
        edges = np.cumsum([0, *words])
        encoded = run(
            self.pitch_words,
            {
                **self.pitches.inputs(names),
                "ph_dur": lengths,
                "word_div": words[None].astype(np.int64),
                "word_dur": np.add.reduceat(lengths[0], edges[:-1])[None],
            },
        )[0]
        notes = [line[0].start - start, *(note.length for note in line), EDGE_FRAMES * FRAME]
        midi = [line[0].pitch, *(note.pitch for note in line), line[-1].pitch]
        return run(
            self.pitch,
            {
                "encoder_out": encoded,
                "ph_dur": lengths,
                "note_midi": np.array([midi], np.float32),
                "note_rest": np.array([[True, *([False] * len(line)), True]]),
                "note_dur": fit_sum(to_frames(notes), total)[None],
                "pitch": np.full((1, total), 60, np.float32),
                "expr": np.ones((1, total), np.float32),
                "retake": np.ones((1, total), bool),
                "spk_embed": self.pitches.speakers(total),
                "steps": np.array(PITCH_STEPS, np.int64),
            },
        )[0]

    def vocode(self, sound: np.ndarray, hz: np.ndarray) -> np.ndarray:
        return self.vocoder.run(None, {"mel": sound.astype(np.float32), "f0": hz.astype(np.float32)})[0].reshape(-1)


def follow(pitch: np.ndarray, melody: np.ndarray, start: float) -> np.ndarray:
    """Moves the voice's own pitch onto the melody, smoothly, where the melody is known."""
    total = pitch.shape[1]
    frames = np.round((start + np.arange(total) * FRAME) * FRAMES_PER_SECOND).astype(int)
    inside = (frames >= 0) & (frames < len(melody))
    wanted = np.full(total, np.nan)
    wanted[inside] = melody[frames[inside]]
    known = np.flatnonzero(np.isfinite(wanted))
    if not len(known):
        return pitch
    gap = np.convolve(np.pad(wanted[known] - pitch[0, known], 2, mode="edge"), np.ones(5) / 5, mode="valid")
    away = np.abs(np.arange(total)[:, None] - known[None]).min(1) * FRAME
    share = np.clip(1 - (away - MELODY_REACH_SECONDS) / MELODY_FADE_SECONDS, 0, 1)
    return pitch + np.interp(np.arange(total), known, gap) * share
