"""Puts generated pictures behind the people of a real clip."""

import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from clip import BT709, FPS, HEIGHT, WIDTH, Camera, frames

# Where the generated picture goes in the frame: left, top, width and height there, and the size the models draw it in.
AREAS = {
    "left": (0, 0, 1296, 720),
    "center": (312, 0, 1296, 720),
    "right": (624, 0, 1296, 720),
    "whole": (0, 0, 1920, 1067),
}
# The video model runs out of GPU memory above about this size.
DRAWN = (1152, 640)
# The map and the buttons in the lower corners stay real, and so do the white letters of the subtitles between them.
CORNERS = [(0, 850, 370, HEIGHT), (1460, 870, WIDTH, HEIGHT)]
SUBTITLES, WHITE, BRIGHT_SCENE = 890, 175, 0.15
NEAR_PERSON, SAME_PERSON = 0.35, 0.4
FEWEST_SHARED_PIXELS, SMALLEST_CHANGE = 500, 1500
TRACKED = (960, 540)
FADE_FRAMES = 8
Mask = np.ndarray


def cut(frame: np.ndarray, area: str) -> np.ndarray:
    left, top, width, height = AREAS[area]
    return cv2.resize(frame[top : top + height, left : left + width], DRAWN, interpolation=cv2.INTER_AREA)


def to_frame(area: str) -> np.ndarray:
    left, top, width, _ = AREAS[area]
    scale = width / DRAWN[0]
    return np.array([[scale, 0, left], [0, scale, top]], np.float32)


def paste(frame: np.ndarray, picture: np.ndarray, area: str) -> np.ndarray:
    left, top, width, height = AREAS[area]
    whole = frame.copy()
    whole[top : top + height, left : left + width] = cv2.resize(picture, (width, height), interpolation=cv2.INTER_CUBIC)
    return whole


def letters(frame: np.ndarray) -> Mask:
    mask = np.zeros(frame.shape[:2], bool)
    mask[SUBTITLES:] = frame[SUBTITLES:].min(2) > WHITE
    return mask


def without_subtitles(frame: np.ndarray) -> np.ndarray:
    """The models would keep the subtitles of the frame they start from, so we paint over them first."""
    mask = letters(frame)
    if mask[SUBTITLES:].mean() > BRIGHT_SCENE:
        return frame
    return cv2.inpaint(frame, cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)), 5, cv2.INPAINT_TELEA)


def near(people: list[Mask]) -> list[Mask]:
    """The people close to the camera, who stay real."""
    tall = []
    for mask in people:
        rows = np.flatnonzero(mask.any(1))
        if rows.size and rows[-1] - rows[0] > NEAR_PERSON * mask.shape[0]:
            tall.append(mask)
    return tall


def together(masks: list[Mask], shape: tuple[int, ...]) -> Mask:
    return np.any(masks, axis=0) if masks else np.zeros(shape[:2], bool)


def soften(mask: Mask, grow: int, blur: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
    return cv2.GaussianBlur(cv2.dilate(mask.astype(np.float32), kernel), (blur, blur), 0)


def match_colors(picture: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Undoes the small color shift that the models add, judged on what both pictures share."""
    matched = picture.astype(np.float32)
    for limit in (90, 45):
        shared = (np.abs(matched - real).sum(2) < limit)[::4, ::4]
        if shared.sum() < FEWEST_SHARED_PIXELS:
            break
        for channel in range(3):
            gain, offset = np.polyfit(
                matched[::4, ::4, channel][shared], real[::4, ::4, channel][shared].astype(float), 1
            )
            matched[..., channel] = matched[..., channel] * gain + offset
    return matched


def changed(picture: np.ndarray, real: np.ndarray, limit: float = 42) -> Mask:
    """Where a picture really shows something new, leaving out redrawn leaves and ripples."""
    blur = 2.5
    soft = cv2.GaussianBlur(picture.astype(np.float32), (0, 0), blur) - cv2.GaussianBlur(
        real.astype(np.float32), (0, 0), blur
    )
    mask = (np.abs(soft).sum(2) > limit).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    big = [label for label in range(1, len(stats)) if stats[label, cv2.CC_STAT_AREA] > SMALLEST_CHANGE]
    return np.isin(labels, big)


def align(edited: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Undoes the zoom that the picture model sometimes adds."""
    move = Camera(edited).move(real)
    if move is None:
        return edited
    size = real.shape[1::-1]
    return cv2.warpAffine(edited, move, size, real.copy(), cv2.INTER_CUBIC, cv2.BORDER_TRANSPARENT)


def keep_real(edited: np.ndarray, real: np.ndarray, people: Mask) -> tuple[np.ndarray, float]:
    """The edited picture where it shows something new and the real one everywhere else, and how much is new."""
    matched = match_colors(align(edited, real), real)
    share = soften(changed(matched, real), 13, 11) * (1 - soften(people, 5, 7))
    share = share[..., None]
    return (matched * share + real * (1 - share)).clip(0, 255).astype(np.uint8), float(share.mean())


def drawn_frames(clips: list[Path]) -> Iterator[np.ndarray]:
    """The generated frames in a row. Each clip starts on the last frame of the one before, which we skip."""
    for path in clips:
        yield from frames(path, DRAWN, matrix="bt601", filters="select=gt(n\\,0)")


def back_and_forth(clips: list[Path]) -> Iterator[np.ndarray]:
    """The generated frames in a row, and then the last clip backwards, so that a longer video keeps moving."""
    yield from drawn_frames(clips)
    yield from list(drawn_frames(clips[-1:]))[-2::-1]


def touched(clips: list[Path], real: np.ndarray) -> np.ndarray:
    """Everything that moves in the generated frames, fading out around it."""
    everything = np.zeros(real.shape[:2], bool)
    for number, frame in enumerate(drawn_frames(clips)):
        if number % 2 == 0:
            everything |= changed(match_colors(frame, real), real, 50)
    return soften(everything, 35, 41)


def edges(area: str) -> np.ndarray:
    """Fades the generated part out towards the borders that lie inside the frame."""
    left, _, width, _ = AREAS[area]
    across = np.linspace(0, width, DRAWN[0], dtype=np.float32)
    fade = np.ones_like(across)
    if left > 0:
        fade *= np.clip(across / 80, 0, 1)
    if left + width < WIDTH:
        fade *= np.clip((width - across) / 80, 0, 1)
    down = np.clip((DRAWN[1] - np.arange(DRAWN[1], dtype=np.float32)) / 60, 0, 1)
    return fade[None] * down[:, None]


class Composer:
    def __init__(self, first: np.ndarray, area: str, clips: list[Path], find_people) -> None:
        self.area, self.clips, self.find_people = area, clips, find_people
        # Set when the joke ends on the real scene, where playing it backwards would bring it back.
        self.leaves = False
        self.real = cut(first, area)
        self.camera = Camera(cv2.resize(first, TRACKED))
        self.place = to_frame(area)
        self.reach = touched(clips, self.real) * edges(area)
        self.start_people = together(near(find_people(first)), first.shape)
        corners = np.zeros((HEIGHT, WIDTH), bool)
        for left, top, right, bottom in CORNERS:
            corners[top:bottom, left:right] = True
        self.corners = soften(corners, 1, 21)
        self.move = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        self.people = np.zeros((HEIGHT, WIDTH), np.float32)
        self.doubles = np.zeros(DRAWN[::-1], np.float32)

    def follow(self, frame: np.ndarray) -> np.ndarray:
        move = self.camera.move(cv2.resize(frame, TRACKED))
        if move is not None:
            self.move = move * np.array([1, 1, WIDTH / TRACKED[0]], np.float32)
        return (np.vstack([self.move, [0, 0, 1]]) @ np.vstack([self.place, [0, 0, 1]]))[:2].astype(np.float32)

    def overlays(self, frame: np.ndarray) -> np.ndarray:
        """Where the game writes over its picture."""
        return np.maximum(self.corners, soften(letters(frame), 5, 3))

    def find_doubles(self, drawn: np.ndarray) -> Mask:
        """The model's own copies of the people who stay real, which must not show beside them."""
        full = cv2.warpAffine(drawn, self.place, (WIDTH, HEIGHT))
        copies = [m for m in near(self.find_people(full)) if (m & self.start_people).sum() > SAME_PERSON * m.sum()]
        everyone = together(copies, full.shape) | self.start_people
        return soften(cut(everyone.astype(np.float32), self.area) > 0, 9, 11)

    def without_doubles(self, drawn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Continues what is drawn around the copies over them, and says how much of it to show where."""
        half = (DRAWN[0] // 2, DRAWN[1] // 2)
        hole = (cv2.resize(self.doubles, half) > 0).astype(np.uint8)
        new = changed(drawn, self.real).astype(np.uint8) * 255
        small = cv2.resize(drawn.clip(0, 255).astype(np.uint8), half, interpolation=cv2.INTER_AREA)
        filled = cv2.resize(cv2.inpaint(small, hole, 5, cv2.INPAINT_TELEA), DRAWN).astype(np.float32)
        reach = cv2.resize(cv2.inpaint(cv2.resize(new, half), hole, 5, cv2.INPAINT_TELEA), DRAWN) / 255
        copies = self.doubles[..., None]
        return drawn * (1 - copies) + filled * copies, self.reach * (1 - self.doubles * (1 - reach))

    def put(self, frame: np.ndarray, drawn: np.ndarray, number: int) -> np.ndarray:
        if number % 2 == 0:
            self.people = soften(together(near(self.find_people(frame)), frame.shape), 5, 7)
        if number % 6 == 0:
            self.doubles = self.find_doubles(drawn)
        place = self.follow(frame)
        clean, reach = self.without_doubles(match_colors(drawn, self.real))
        sharp = clean + 0.4 * (clean - cv2.GaussianBlur(clean, (0, 0), 1.2))
        picture = cv2.warpAffine(sharp, place, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        share = cv2.warpAffine(reach.astype(np.float32), place, (WIDTH, HEIGHT)) * (1 - self.overlays(frame))
        share = share * (1 - self.people) * min(1, (number + 1) / FADE_FRAMES)
        mixed = picture * share[..., None] + frame * (1 - share[..., None])
        return mixed.clip(0, 255).astype(np.uint8)


def render(clip: Path, cut_at: tuple[int, int, int], composer: Composer, target: Path) -> None:
    """Writes the silent video: the frames from the first number to the last, faked from the middle one on."""
    begin, fake_at, end = cut_at
    size = f"{WIDTH}x{HEIGHT}"
    command = [
        "nice",
        "-n",
        "19",
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        size,
    ]
    command += ["-r", str(FPS), "-i", "pipe:0", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
    command += ["-c:v", "libx264", "-preset", "medium", "-crf", "16", *BT709, str(target)]
    drawn = drawn_frames(composer.clips) if composer.leaves else back_and_forth(composer.clips)
    picture = None
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin
        real = frames(clip, (WIDTH, HEIGHT), filters=f"select=between(n\\,{begin}\\,{end - 1})")
        for number, frame in enumerate(real, begin):
            if number >= fake_at:
                picture = next(drawn, picture)
            made = composer.put(frame, picture, number - fake_at) if number >= fake_at else frame
            encoder.stdin.write(made.tobytes())
    if encoder.returncode:
        raise ValueError("the video did not encode")
