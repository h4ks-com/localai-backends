"""The three steps of a fake clip: look at the real one, try pictures, make the video."""

import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from clip import FPS, Shot, fetch, ffmpeg, frame_at, frames, speech_wav, still_shots
from fake import AREAS, Composer, cut, keep_real, near, paste, render, together, without_subtitles
from localai import LocalAI, jpeg
from sound import Effects, Sound, add_sound

LOOK_SECONDS = 24
PART_FRAMES = 57
PART_SECONDS = (PART_FRAMES - 1) / FPS
MOST_PARTS = 3
LEAD_IN = 1.0
BEFORE_SPEECH = 0.7
LONGEST_BEFORE = 4.0
AFTER_SPEECH = 0.3
LONGEST_AFTER = 1.8
KEEP_DAYS = 14
MOST_WORDS = 0.7
PREVIEW = (960, 540)
KEEP_REST = " Keep the camera, the framing and everything else in the picture exactly the same."
PICTURE_TRIES, MOST_CHANGED = 3, 0.35


def choose_shot(shots: list[Shot]) -> Shot:
    """The first shot long enough for a joke in two parts, else the longest one."""
    needed = LEAD_IN + 2 * PART_SECONDS
    for shot in shots:
        if shot.seconds >= needed:
            return shot
    longest = max(shots, key=lambda shot: shot.seconds)
    if longest.seconds < LEAD_IN + PART_SECONDS:
        raise ValueError(
            f"the camera moves too much here. It stays still for at most {longest.seconds:.1f} seconds, "
            f"{longest.start:.0f} seconds after this moment. Choose a calmer moment"
        )
    return longest


def choose_begin(start: float, lines: list[dict]) -> float:
    """Begins the video just before the line that leads to the joke."""
    before = [line["start"] for line in lines if start - LONGEST_BEFORE < line["start"] < start]
    return max(0.0, min([first - BEFORE_SPEECH for first in before] + [start - 2.0]))


def choose_end(drawn_until: float, still_until: float, lines: list[dict]) -> float:
    """Lets whoever is talking finish, as long as the camera stays still."""
    ends = [line["end"] + AFTER_SPEECH for line in lines if line["start"] < drawn_until < line["end"] + AFTER_SPEECH]
    return max(drawn_until, min([still_until, drawn_until + LONGEST_AFTER, *ends])) if ends else drawn_until


@dataclass
class Joke:
    """Which clip it is in, the second it starts, the part of the frame it happens in, and the seed for the models."""

    job: str
    at: float
    area: str
    seed: int = 7

    def __post_init__(self) -> None:
        if self.area not in AREAS:
            raise ValueError(f"choose an area out of {', '.join(AREAS)}")


class Jobs:
    def __init__(self, folder: Path, localai: LocalAI) -> None:
        self.folder, self.localai = folder, localai

    def open(self, job: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", job) or not (self.folder / job / "look.json").is_file():
            raise ValueError("look at the clip first")
        return self.folder / job

    def clean(self) -> None:
        for old in self.folder.glob("*"):
            if time.time() - old.stat().st_mtime > KEEP_DAYS * 86400:
                shutil.rmtree(old)

    def look(self, url: str, start: float) -> dict:
        """Finds the still part of the clip, what people say in it, and the moment for the joke."""
        job = uuid.uuid4().hex[:12]
        folder = self.folder / job
        folder.mkdir(parents=True)
        self.clean()
        clip = folder / "clip.mov"
        fetch(url, start, LOOK_SECONDS, clip)
        shot = choose_shot(still_shots(clip))
        lines = self.localai.speech(speech_wav(clip, folder / "speech.wav"))
        latest = max(shot.end - 2 * PART_SECONDS, shot.start + LEAD_IN)
        found = {"job": job, "earliest": shot.start + LEAD_IN, "latest": latest, "lines": lines}
        found["still_until"] = shot.end
        (folder / "look.json").write_text(json.dumps(found))
        ends = [line["end"] for line in lines if found["earliest"] <= line["end"] <= latest]
        found["at"] = ends[0] if ends else found["earliest"]
        first = frame_at(clip, round(found["at"] * FPS))
        return {**found, "picture": jpeg(cv2.resize(first, PREVIEW, interpolation=cv2.INTER_AREA))}

    def first(self, folder: Path, at: float) -> np.ndarray:
        """The real frame that the joke starts from, without its subtitles."""
        return without_subtitles(frame_at(folder / "clip.mov", round(at * FPS)))

    def picture(self, joke: Joke, name: str, prompt: str, source: str = "") -> dict:
        """Draws the joke into the real frame, or into an earlier picture of it."""
        folder = self.open(joke.job)
        first = self.first(folder, joke.at)
        people = together(near(self.localai.people(first)), first.shape).astype(np.float32)
        real, stay = cut(first, joke.area), cut(people, joke.area) > 0
        drawing = load(folder, source) if source else real
        tries = []
        for seed in range(joke.seed, joke.seed + PICTURE_TRIES):
            tries.append(keep_real(self.localai.edit(drawing, prompt + KEEP_REST, seed), real, stay))
            if tries[-1][1] < MOST_CHANGED:
                break
        edited = min(tries, key=lambda made: made[1])[0]
        cv2.imwrite(str(picture_path(folder, name)), edited)
        whole = paste(first, edited, joke.area)
        return {"name": name, "picture": jpeg(cv2.resize(whole, PREVIEW, interpolation=cv2.INTER_AREA))}

    def video(self, joke: Joke, steps: list[dict], sounds: list[dict], target: Path) -> None:
        """Makes the clip. Each step moves to a picture, and the picture named `first` is the real frame."""
        folder = self.open(joke.job)
        look = json.loads((folder / "look.json").read_text())
        steps = steps[: max(1, min(MOST_PARTS, int((look["still_until"] - joke.at) / PART_SECONDS)))]
        for step in steps:
            if "edit" in step:
                self.picture(joke, step["picture"], step["edit"], step.get("source", ""))
        self.localai.unload("picture")
        first = self.first(folder, joke.at)
        self.animate(folder, cut(first, joke.area), steps, joke.seed)
        self.localai.unload("video")
        self.assemble(joke, steps, sounds, target)

    def assemble(self, joke: Joke, steps: list[dict], sounds: list[dict], target: Path) -> None:
        folder = self.open(joke.job)
        look = json.loads((folder / "look.json").read_text())
        clips = [folder / f"part{number}.mp4" for number in range(len(steps))]
        composer = Composer(self.first(folder, joke.at), joke.area, clips, self.localai.people)
        composer.leaves = steps[-1]["picture"] == "first"
        look["begin"] = round(choose_begin(joke.at, look["lines"]) * FPS)
        look["fake_at"] = round(joke.at * FPS)
        drawn_until = joke.at + len(clips) * PART_SECONDS
        end = round(choose_end(drawn_until, look["still_until"], look["lines"]) * FPS) - 1
        render(folder / "clip.mov", (look["begin"], look["fake_at"], end), composer, folder / "silent.mp4")
        self.localai.unload("people")
        self.finish(folder, look, (end - look["begin"]) / FPS, sounds, target)

    def animate(self, folder: Path, real: np.ndarray, steps: list[dict], seed: int) -> None:
        before = real
        for number, step in enumerate(steps):
            after = real if step["picture"] == "first" else load(folder, step["picture"])
            clip = folder / f"part{number}.mp4"
            clip.write_bytes(self.localai.animate(before, after, step["motion"], PART_FRAMES, seed))
            before = last_frame(clip, real.shape[1::-1])

    def finish(self, folder: Path, look: dict, seconds: float, sounds: list[dict], target: Path) -> None:
        """Adds the sounds, and turns them down when they cover what people say."""
        begin = look["begin"] / FPS
        lines = [{**line, "start": line["start"] - begin, "end": line["end"] - begin} for line in look["lines"]]
        lines = [line for line in lines if line["start"] >= 0 and line["end"] <= seconds]
        real = folder / "real.wav"
        ffmpeg("-ss", f"{begin:.3f}", "-t", f"{seconds:.3f}", "-i", str(folder / "clip.mov"), "-vn", str(real))
        made = []
        for number, sound in enumerate(sounds):
            path = folder / f"sound{number}.wav"
            path.write_bytes(self.localai.sound(sound["sound"], float(sound.get("seconds", 2))))
            made.append(Sound(path, look["fake_at"] / FPS - begin + float(sound["at"])))
        self.localai.unload("sound")
        wanted = words(lines)
        for level in (1.0, 0.35, 0.1):
            add_sound((folder / "silent.mp4", real), Effects(made, lines, level), seconds, target)
            heard = words(self.localai.speech(speech_wav(target, folder / "heard.wav")))
            if len(wanted & heard) >= MOST_WORDS * len(wanted):
                break
        self.localai.unload("speech")


def words(lines: list[dict]) -> set[str]:
    return set(re.findall(r"[^\W_]+", " ".join(line["text"] for line in lines).lower()))


def picture_path(folder: Path, name: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]{1,40}", name):
        raise ValueError("name the pictures with small letters and digits")
    return folder / f"{name}.png"


def load(folder: Path, name: str) -> np.ndarray:
    picture = cv2.imread(str(picture_path(folder, name)))
    if picture is None:
        raise ValueError(f"there is no picture {name}")
    return picture


def last_frame(clip: Path, size: tuple[int, int]) -> np.ndarray:
    *_, last = frames(clip, size, matrix="bt601")
    return last
