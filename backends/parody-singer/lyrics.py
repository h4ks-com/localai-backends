"""Turns written lyrics into the voice's phonemes and puts one syllable on each note."""

import unicodedata
from dataclasses import dataclass

import espeakng_loader
from phonemizer import phonemize
from phonemizer.backend.espeak.wrapper import EspeakWrapper
from score import Note, syllables

EspeakWrapper.set_library(espeakng_loader.get_library_path())
EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

ESPEAK_VOICE = {"pt": "pt-br"}
STRESS = "ˈ"
FEWEST_SYLLABLES = 0.6
ONSET_CLUSTER = 2
# espeak's sounds and the phonemes they become, longest first.
SOUNDS = {
    "pt": [
        (unicodedata.normalize("NFD", sound), phonemes.split())
        for sound, phonemes in (
            *(("ɐ̃ʊ̃", "an w"), ("eɪŋ", "en"), ("eɪm", "en"), ("ɐ̃ŋ", "an"), ("ũŋ", "un"), ("iŋ", "in"), ("oŋ", "on")),
            *(("aɪ", "a y"), ("eɪ", "e y"), ("ɛɪ", "eh y"), ("ɔɪ", "oh y"), ("oɪ", "o y"), ("uɪ", "u y")),
            *(("aʊ", "a w"), ("eʊ", "e w"), ("ɛʊ", "eh w"), ("iʊ", "i w"), ("ow", "o w")),
            *(
                ("dʒ", "dj"),
                ("tʃ", "ch"),
                ("lj", "lh"),
                ("ɐ̃", "an"),
                ("ẽ", "en"),
                ("ĩ", "in"),
                ("õ", "on"),
                ("ũ", "un"),
            ),
            *(("æ", "ax"), ("ɐ", "ax"), ("ɛ", "eh"), ("ɔ", "oh"), ("ʊ", "u0"), ("ɪ", "i0"), ("y", "i0"), ("ə", "")),
            *(("ʃ", "sh"), ("ʒ", "j"), ("ɲ", "nh"), ("ʎ", "lh"), ("ɾ", "r"), ("x", "h"), ("ɡ", "g"), ("j", "y")),
            *(("ŋ", ""), ("ˌ", ""), ("-", "")),
            *((letter, letter) for letter in "aeioubcdfghklmnprstvwz"),
        )
    ]
}
VOWELS = {"a", "an", "ax", "e", "eh", "en", "i", "i0", "in", "o", "oh", "on", "u", "u0", "un"}
GLIDES = {"i": "y", "i0": "y", "u": "w", "u0": "w"}
CLUSTER_STARTS = {"p", "b", "t", "d", "k", "g", "f", "v"}
CLUSTER_ENDS = {"r", "l", "w", "y"}


class LyricsError(ValueError):
    """The lyrics cannot be sung on these notes."""


@dataclass
class Syllable:
    phonemes: list[str]
    stressed: bool
    starts_word: bool


def word_sounds(ipa: str, language: str) -> list[tuple[str, bool]]:
    """Each phoneme of a word and whether it is the stressed vowel."""
    ipa = unicodedata.normalize("NFD", ipa)
    sounds: list[tuple[str, bool]] = []
    at, stressed = 0, False
    while at < len(ipa):
        if ipa[at] == STRESS:
            stressed, at = True, at + 1
            continue
        match = next(((sound, names) for sound, names in SOUNDS[language] if ipa.startswith(sound, at)), None)
        if match is None:
            raise LyricsError(f"the voice has no sound for {ipa[at]!r} in {ipa!r}")
        for name in match[1]:
            sounds.append((name, stressed and name in VOWELS))
            stressed = stressed and name not in VOWELS
        at += len(match[0])
    return soften_r(sounds)


def soften_r(sounds: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """An r before a consonant is breathed. We drop a final r, which the voice turns into a rasp."""
    softened = []
    for (name, stressed), after in zip(sounds, [*(name for name, _ in sounds[1:]), None], strict=True):
        if name == "r" and after is None:
            continue
        breathed = name == "r" and after not in VOWELS and after not in CLUSTER_ENDS
        softened.append(("h" if breathed else name, stressed))
    return softened


def onset_length(between: list[str]) -> int:
    """How many of the consonants between two vowels start the second syllable."""
    if len(between) == 1:
        return 0 if between[0] in GLIDES.values() else 1
    cluster = len(between) > 1 and between[-1] in CLUSTER_ENDS and between[-2] in CLUSTER_STARTS
    return ONSET_CLUSTER if cluster else min(1, len(between))


def split_word(sounds: list[tuple[str, bool]]) -> list[Syllable]:
    names = [name for name, _ in sounds]
    vowels = [i for i, name in enumerate(names) if name in VOWELS]
    if not vowels:
        raise LyricsError(f"no vowel to sing in {' '.join(names)!r}")
    split, start = [], 0
    for vowel, following in zip(vowels, [*vowels[1:], None], strict=True):
        end = len(names) if following is None else following - onset_length(names[vowel + 1 : following])
        split.append(Syllable(names[start:end], sounds[vowel][1], start == 0))
        start = end
    return split


def spoken(text: str, language: str) -> list[Syllable]:
    ipa = phonemize(text, language=ESPEAK_VOICE[language], backend="espeak", with_stress=True, strip=True)
    words = [word_sounds(word, language) for word in str(ipa).split()]
    return [syllable for word in words if word for syllable in split_word(word)]


def joins(first: Syllable, second: Syllable) -> bool:
    meeting = first.phonemes[-1] in VOWELS and second.phonemes[0] in VOWELS
    return second.starts_word and meeting and not (first.stressed and second.stressed)


def join(first: Syllable, second: Syllable) -> Syllable:
    if first.stressed or (len(second.phonemes) == 1 and second.phonemes[0] in GLIDES):
        phonemes = [*first.phonemes, GLIDES.get(second.phonemes[0], ""), *second.phonemes[1:]]
    else:
        phonemes = [*first.phonemes[:-1], GLIDES.get(first.phonemes[-1], ""), *second.phonemes]
    return Syllable([name for name in phonemes if name], first.stressed or second.stressed, first.starts_word)


def elide(line: list[Syllable], count: int) -> list[Syllable]:
    """Joins the vowels where two words meet, as people sing them, until the line has `count` syllables."""
    while len(line) > count:
        places = [i for i in range(len(line) - 1) if joins(line[i], line[i + 1])]
        if not places:
            break
        at = min(places, key=lambda i: line[i].stressed + line[i + 1].stressed)
        line = [*line[:at], join(line[at], line[at + 1]), *line[at + 2 :]]
    return line


def put_on_notes(line: list[Syllable], notes: list[Note], language: str) -> None:
    while syllables(notes) > len(line):
        free = [i for i in range(1, len(notes)) if not notes[i].slur]
        notes[min(free, key=lambda i: (abs(notes[i].pitch - notes[i - 1].pitch), -i))].slur = True
    at = -1
    for note in notes:
        at += not note.slur
        note.phonemes = [f"{language}/{name}" for name in line[at].phonemes]


def set_lyrics(text: str, lines: list[list[Note]], language: str) -> None:
    """Gives every note its phonemes, or says which lines do not fit."""
    if language not in SOUNDS:
        raise LyricsError(f"we sing in {', '.join(SOUNDS)}")
    written = [line.strip() for line in text.splitlines() if line.strip()]
    if len(written) != len(lines):
        raise LyricsError(f"the song has {len(lines)} lines and the lyrics have {len(written)}")
    problems = []
    for number, (words, notes) in enumerate(zip(written, lines, strict=True), 1):
        notes[0].slur = False
        need = syllables(notes)
        line = elide(spoken(words, language), need)
        if FEWEST_SYLLABLES * need <= len(line) <= need:
            put_on_notes(line, notes, language)
        else:
            problems.append(f"line {number} ({words}) has {len(line)} syllables and needs {need}")
    if problems:
        raise LyricsError("; ".join(problems))
