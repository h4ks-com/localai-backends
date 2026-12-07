"""Takes the singer out of a song and puts a new vocal in their place."""

import numpy as np
import pyloudnorm
from localai import LocalAI
from scipy.signal import butter, sosfilt
from score import SAMPLE_RATE

VOCAL_DB = -0.9
LOW_CUT = butter(2, 80, "highpass", fs=SAMPLE_RATE, output="sos")
ECHOES = ((0.047, 0.10), (0.083, 0.07), (0.131, 0.05))
FADE_IN_SECONDS = 0.3
FADE_OUT_SECONDS = 1.6
PEAK_LEVEL = 0.95


def separate(song: np.ndarray, localai: LocalAI, model: str) -> tuple[np.ndarray, np.ndarray]:
    """The singer alone in mono, and the song without them in stereo."""
    vocals = np.atleast_2d(localai.transform(model, {"stem": "vocals"}, audio=song))
    count = min(song.shape[-1], vocals.shape[-1])
    return vocals[:, :count].mean(0), song[:, :count] - vocals[:, :count]


def loudness(audio: np.ndarray) -> float:
    return pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(audio)


def in_a_room(vocal: np.ndarray) -> np.ndarray:
    dry = sosfilt(LOW_CUT, vocal)
    wet = dry.copy()
    for seconds, level in ECHOES:
        delay = int(seconds * SAMPLE_RATE)
        wet[delay:] += dry[:-delay] * level
    return wet


def mix(instrumental: np.ndarray, vocal: np.ndarray, original: np.ndarray) -> np.ndarray:
    """The instrumental with the vocal as loud as the original singer was."""
    gain = 10 ** ((loudness(original) - loudness(vocal) + VOCAL_DB) / 20)
    song = instrumental + gain * in_a_room(vocal)
    fade_in, fade_out = int(FADE_IN_SECONDS * SAMPLE_RATE), int(FADE_OUT_SECONDS * SAMPLE_RATE)
    song[:, :fade_in] *= np.linspace(0, 1, fade_in)
    song[:, -fade_out:] *= np.linspace(1, 0, fade_out)
    return song * PEAK_LEVEL / np.abs(song).max()
