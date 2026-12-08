"""Adds the sounds of the fake part under the real sound of a clip."""

from dataclasses import dataclass
from pathlib import Path

from clip import ffmpeg

LOUD, UNDER_SPEECH = 0.5, 0.12
SPEECH_MARGIN = 0.2


@dataclass
class Sound:
    path: Path
    at: float


@dataclass
class Effects:
    """The new sounds, the lines they must stay under, timed from the start of the video, and how loud they are."""

    sounds: list[Sound]
    lines: list[dict]
    level: float


def spoken(lines: list[dict]) -> str:
    """An ffmpeg expression that is 1 while somebody talks."""
    spans = [f"between(t,{line['start'] - SPEECH_MARGIN:.2f},{line['end'] + SPEECH_MARGIN:.2f})" for line in lines]
    return "+".join(spans) or "0"


def add_sound(parts: tuple[Path, Path], effects: Effects, seconds: float, target: Path) -> None:
    """Joins the silent video and its real sound, the two parts, with the new sounds."""
    inputs = [argument for part in parts for argument in ("-i", str(part))]
    chains = ["[1:a]aresample=48000,aformat=channel_layouts=stereo[real]"]
    names = ["[real]"]
    under, loud = UNDER_SPEECH * effects.level, LOUD * effects.level
    quiet = f"volume='if({spoken(effects.lines)},{under:.3f},{loud:.3f})':eval=frame"
    for number, sound in enumerate(effects.sounds):
        inputs += ["-i", str(sound.path)]
        delay = f"adelay={int(sound.at * 1000)}:all=1"
        chains.append(f"[{number + 2}:a]aresample=48000,aformat=channel_layouts=stereo,{delay},{quiet}[new{number}]")
        names.append(f"[new{number}]")
    end = f"atrim=0:{seconds:.3f},afade=t=out:st={seconds - 0.25:.3f}:d=0.25"
    finish = f"{end},loudnorm=I=-16:TP=-1.5:LRA=18,aresample=48000"
    chains.append(f"{''.join(names)}amix=inputs={len(names)}:normalize=0:duration=longest,{finish}[out]")
    output = ["-map", "0:v", "-map", "[out]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    ffmpeg(*inputs, "-filter_complex", ";".join(chains), *output, "-t", f"{seconds:.3f}", str(target))
