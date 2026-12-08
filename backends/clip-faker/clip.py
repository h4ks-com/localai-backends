"""Reads clips and finds the parts where the camera stays still enough to put something into them."""

import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 1920, 1080, 30
FILL = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:out_color_matrix=bt709"
FIT = f"fps={FPS},{FILL},crop={WIDTH}:{HEIGHT}"
BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
LOOK_FPS = 10
LOOK_SIZE = (640, 360)
SCALE_RANGE = (0.88, 1.13)
MOST_SHIFT = 0.06
FEWEST_MATCHES = 40


def ffmpeg(*arguments: str) -> bytes:
    command = ["nice", "-n", "19", "ffmpeg", "-nostdin", "-loglevel", "error", "-y", *arguments]
    try:
        return subprocess.run(command, check=True, capture_output=True).stdout
    except subprocess.CalledProcessError as error:
        raise ValueError(f"ffmpeg failed: {error.stderr.decode()[-400:]}") from error


def fetch(url: str, start: float, seconds: float, target: Path) -> None:
    """Saves a part of a video from the web as a clean clip of our own size and frame rate."""
    if not url.startswith(("http://", "https://")):
        raise ValueError("the clip must be an http link to a video file")
    source = ["-protocol_whitelist", "http,https,tcp,tls", "-ss", str(start), "-t", str(seconds), "-i", url]
    encode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv420p", *BT709]
    ffmpeg(*source, "-vf", f"{FIT},setsar=1", *encode, "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(target))


def speech_wav(path: Path, wav: Path) -> bytes:
    ffmpeg("-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(wav))
    return wav.read_bytes()


def frames(path: Path, size: tuple[int, int], matrix: str = "bt709", filters: str = "null") -> Iterator[np.ndarray]:
    """The frames of a video, one at a time, because a whole clip takes gigabytes."""
    width, height = size
    convert = f"{filters},scale={width}:{height}:in_color_matrix={matrix}:in_range=tv,format=bgr24"
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "4", "-i", str(path), "-an", "-vf", convert]
    command += ["-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    with subprocess.Popen(["nice", "-n", "19", *command], stdout=subprocess.PIPE) as process:
        assert process.stdout
        while len(data := process.stdout.read(width * height * 3)) == width * height * 3:
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)


def frame_at(path: Path, number: int) -> np.ndarray:
    for frame in frames(path, (WIDTH, HEIGHT), filters=f"select=eq(n\\,{number})"):
        return frame
    raise ValueError(f"the clip has no frame {number}")


class Camera:
    """Follows how the camera moves after a first frame, from the upper part where no subtitles are."""

    def __init__(self, first: np.ndarray) -> None:
        self.detector = cv2.ORB.create(2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.points, self.looks = self.find(first)

    def find(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        area = np.zeros_like(gray)
        area[: int(gray.shape[0] * 0.6)] = 255
        return self.detector.detectAndCompute(gray, area)

    def move(self, frame: np.ndarray) -> np.ndarray | None:
        """The shift and zoom from the first frame to this one, or nothing when they do not show the same place."""
        points, looks = self.find(frame)
        if looks is None or self.looks is None:
            return None
        pairs = self.matcher.match(self.looks, looks)
        if len(pairs) < FEWEST_MATCHES:
            return None
        before = np.array([self.points[pair.queryIdx].pt for pair in pairs], np.float32)
        after = np.array([points[pair.trainIdx].pt for pair in pairs], np.float32)
        move, kept = cv2.estimateAffinePartial2D(before, after, ransacReprojThreshold=2)
        if move is None or kept.sum() < FEWEST_MATCHES:
            return None
        scale = float(np.hypot(move[0, 0], move[1, 0]))
        steady = np.array([[scale, 0, move[0, 2]], [0, scale, move[1, 2]]], np.float32)
        corner = np.array([frame.shape[1], frame.shape[0], 1], np.float32)
        if abs(steady @ corner - corner[:2]).max() < 1 and abs(steady[:, 2]).max() < 1:
            return np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        return steady


def stays(move: np.ndarray | None) -> bool:
    if move is None:
        return False
    middle = np.array([LOOK_SIZE[0] / 2, LOOK_SIZE[1] / 2, 1])
    shift = abs(move @ middle - middle[:2]).max() / LOOK_SIZE[0]
    return SCALE_RANGE[0] < move[0, 0] < SCALE_RANGE[1] and shift < MOST_SHIFT


@dataclass
class Shot:
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return self.end - self.start


def still_shots(path: Path) -> list[Shot]:
    """The parts of a clip where the camera stays nearly still."""
    shots: list[Shot] = []
    camera = None
    first = last = 0
    for number, frame in enumerate(frames(path, LOOK_SIZE, filters=f"fps={LOOK_FPS}")):
        last = number
        if camera is None or not stays(camera.move(frame)):
            if camera is not None:
                shots.append(Shot(first / LOOK_FPS, (number - 1) / LOOK_FPS))
            camera, first = Camera(frame), number
    shots.append(Shot(first / LOOK_FPS, last / LOOK_FPS))
    return shots
