"""Gives a vocal somebody else's timbre and keeps its words clear.

A voice converter blurs consonants, so we take the timbre from a few conversions, the consonants from the vocal we
converted, and let the voicebank's vocoder rebuild the result on the vocal's exact pitch."""

import io
import itertools
from collections.abc import Callable

import librosa
import numpy as np
import parselmouth
import requests
import soundfile
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from score import FRAME_SAMPLES, FRAMES_PER_SECOND, SAMPLE_RATE, Note
from voicebank import HOP, Phone

FFT = 2048
MEL = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=FFT, n_mels=128, fmin=40, fmax=16000)
CONVERSIONS = 2
CONVERTER_SETTINGS = {"f0_condition": "true", "auto_f0_adjust": "false", "num_inference_steps": "40"}
CONVERTER_TIMEOUT_SECONDS = 300
REFERENCE_SECONDS = 24
REFERENCE_SILENCE_DB = 34
SHORTEST_PIECE_SECONDS = 2.0
ENVELOPE_HOP = 220
MAX_LAG_FRAMES = 100
MAX_MEL_LAG_FRAMES = 2
LOUD_MEL = 6.5
LOUDEST_MEL = 3.0
TIMBRE_SMOOTH_FRAMES = 0.04 * SAMPLE_RATE / HOP
CONSONANT_REACH_FRAMES = 15
HARD = {"s", "sh", "f", "t", "k", "p", "ch", "h", "x", "hr"}
SOFT = {"b", "d", "g", "dj", "v", "z", "j", "m", "n", "nh", "l", "lh", "r"}


def praat_pitch(audio: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """MIDI pitch every 10 ms, NaN where nothing is sung, and how clear it is from 0 to 1."""
    track = parselmouth.Sound(audio.astype(float), SAMPLE_RATE).to_pitch_ac(
        1 / FRAMES_PER_SECOND, 65, pitch_ceiling=600
    )
    hz, strength = track.selected_array["frequency"], track.selected_array["strength"]
    midi, sure = np.full(count, np.nan), np.zeros(count)
    frames = round(track.xs()[0] * FRAMES_PER_SECOND) + np.arange(len(hz))
    sung = (hz > 0) & (frames < count)
    midi[frames[sung]], sure[frames[sung]] = librosa.hz_to_midi(hz[sung]), strength[sung]
    return midi, sure


def level(audio: np.ndarray, hop: int) -> np.ndarray:
    return librosa.feature.rms(y=audio, frame_length=1024, hop_length=hop)[0]


def pieces(vocal: np.ndarray, lines: list[list[Note]]) -> list[tuple[int, int]]:
    """Cuts the vocal in the quiet between lines. A converter loses its place in a long vocal and has too little to
    go by in a very short one."""
    quiet, cuts, start = level(vocal, FRAME_SAMPLES), [0], lines[0][0].start
    for line, following in itertools.pairwise(lines):
        end, begin = line[-1].end, following[0].start
        if end - start < SHORTEST_PIECE_SECONDS:
            continue
        first = max(0, int(end * FRAMES_PER_SECOND) - 5)
        gap = quiet[first : int(begin * FRAMES_PER_SECOND) + 6]
        cuts.append((first + int(np.argmin(gap))) * FRAME_SAMPLES)
        start = begin
    return list(zip(cuts, [*cuts[1:], len(vocal)], strict=True))


def wav(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    soundfile.write(buffer, audio, SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


def voice_sample(audio: np.ndarray) -> np.ndarray:
    parts = [audio[a:b] for a, b in librosa.effects.split(audio, top_db=REFERENCE_SILENCE_DB)]
    return np.concatenate(parts)[: REFERENCE_SECONDS * SAMPLE_RATE]


def line_up(audio: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Moves a conversion to when the vocal is sung, at the vocal's loudness, silent where the vocal is."""
    ours, theirs = level(like, ENVELOPE_HOP), level(audio, ENVELOPE_HOP)
    count = min(len(ours), len(theirs))
    a, b = ours[:count] - ours[:count].mean(), theirs[:count] - theirs[:count].mean()

    def match(lag: int) -> float:
        return float(np.dot(a[max(0, -lag) : count - max(0, lag)], b[max(0, lag) : count - max(0, -lag)]))

    reach = min(MAX_LAG_FRAMES, count - 1)
    lag = max(range(-reach, reach + 1), key=match) * ENVELOPE_HOP
    moved = audio[lag:] if lag > 0 else np.pad(audio, (-lag, 0))
    moved = np.pad(moved, (0, max(0, len(like) - len(moved))))[: len(like)]
    sounding = np.convolve(ours > np.abs(like).max() * 0.006, np.ones(9), "same") > 0
    gate = np.repeat(sounding, ENVELOPE_HOP)[: len(like)].astype(np.float32)
    moved = moved * np.convolve(gate, np.ones(661) / 661, "same")
    return moved * np.sqrt(np.mean(like**2)) / (np.sqrt(np.mean(moved**2)) + 1e-9)


class Converter:
    """A LocalAI model that converts voices on /audio/transform."""

    def __init__(self, url: str, model: str) -> None:
        self.url, self.model = url, model

    def convert(self, vocal: np.ndarray, reference: np.ndarray, seed: int) -> np.ndarray:
        settings = {**CONVERTER_SETTINGS, "seed": str(seed)}
        answer = requests.post(
            f"{self.url}/audio/transform",
            data={"model": self.model, **{f"params[{key}]": value for key, value in settings.items()}},
            files={"audio": ("vocal.wav", wav(vocal)), "reference": ("reference.wav", wav(reference))},
            timeout=CONVERTER_TIMEOUT_SECONDS,
        )
        answer.raise_for_status()
        audio, _ = librosa.load(io.BytesIO(answer.content), sr=SAMPLE_RATE)
        return line_up(audio, vocal)

    def take(self, vocal: np.ndarray, cuts: list[tuple[int, int]], reference: np.ndarray, seed: int) -> np.ndarray:
        return np.concatenate([self.convert(vocal[a:b], reference, seed) for a, b in cuts])


def mel(audio: np.ndarray) -> np.ndarray:
    pad = (FFT - HOP) // 2
    spectrum = librosa.stft(np.pad(audio, (pad, pad + 1), mode="reflect"), n_fft=FFT, hop_length=HOP, center=False)
    return np.log(np.maximum(MEL @ np.abs(spectrum), 1e-5)).T


def changes(sound: np.ndarray) -> np.ndarray:
    return np.maximum(0, np.diff(sound, axis=0)).sum(1)


def matched(sound: np.ndarray, like: np.ndarray) -> np.ndarray:
    """The sound at the other's loudness, moved by a frame or two so that both change together."""
    loudest = like.max(1) > like.max() - LOUDEST_MEL
    sound = sound + np.median((like - sound)[loudest])
    lags = range(-MAX_MEL_LAG_FRAMES, MAX_MEL_LAG_FRAMES + 1)
    lag = max(lags, key=lambda lag: float(np.dot(changes(like), np.roll(changes(sound), -lag))))
    return np.roll(sound, -lag, axis=0)


def consonants(phones: list[Phone], count: int) -> np.ndarray:
    """From 0 in a vowel to 1 around a hard consonant, for every frame."""
    strength = np.zeros(count)
    for phone in phones:
        name = phone.name.split("/")[-1]
        first, last = int(phone.start * SAMPLE_RATE / HOP), int(np.ceil(phone.end * SAMPLE_RATE / HOP))
        strength[max(0, first) : max(0, last)] = 1.0 if name in HARD else 0.8 if name in SOFT else 0.0
    return gaussian_filter1d(maximum_filter1d(strength, CONSONANT_REACH_FRAMES), 1.5)[:, None]


def vocal_hz(vocal: np.ndarray, count: int) -> np.ndarray:
    track = parselmouth.Sound(vocal.astype(float), SAMPLE_RATE).to_pitch_ac(
        0.005, 60, voicing_threshold=0.35, pitch_ceiling=520
    )
    hz = track.selected_array["frequency"]
    sung = hz > 0
    return np.exp(np.interp((np.arange(count) + 0.5) * HOP / SAMPLE_RATE, track.xs()[sung], np.log(hz[sung])))


def fuse(vocal: np.ndarray, takes: list[np.ndarray], phones: list[Phone], vocode: Callable) -> np.ndarray:
    own = mel(vocal)
    count = len(own)
    timbre = np.median([matched(mel(take)[:count], own) for take in takes], axis=0)
    loud = own.max(1) > own.max() - LOUD_MEL
    weight = loud.astype(float)[:, None] + 1e-4
    difference = gaussian_filter1d((timbre - own) * weight, TIMBRE_SMOOTH_FRAMES, axis=0)
    articulated = own + difference / gaussian_filter1d(weight, TIMBRE_SMOOTH_FRAMES, axis=0)
    share = consonants(phones, count)
    nearly_loud = loud | (gaussian_filter1d(loud.astype(float), 2) > 0.02)  # noqa: PLR2004
    sound = np.where(nearly_loud[:, None], timbre * (1 - share) + articulated * share, own)
    return vocode(sound[None], vocal_hz(vocal, count)[None])[: len(vocal)]


def give_timbre(
    vocal: np.ndarray, lines: list[list[Note]], reference: np.ndarray, converter: Converter
) -> list[np.ndarray]:
    cuts, sample = pieces(vocal, lines), voice_sample(reference)
    return [converter.take(vocal, cuts, sample, seed) for seed in range(1, CONVERSIONS + 1)]
