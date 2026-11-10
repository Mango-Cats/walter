"""Prosodic similarity between two drug names, from Filipino stress placement.

Each name is reduced to its core word (see core_name) and transcribed with the stress
mark that the Filipino G2P adds. The features then compare where the stress falls and
the sound of the stressed part of the word:
    - fil_stress_from_end_match: stress falls on the same syllable, counted from the end.
    - fil_rhythm_similarity: edit similarity of the two stress patterns (such as 0-1-0).
    - fil_stressed_syllable_aline: ALINE on the stressed syllables alone.
    - fil_post_tonic_aline: ALINE from the stressed vowel to the end of the word.
"""

from dataclasses import dataclass

PROSODY_ALINE_CONFIG: str = "aline_cangu"
FIL_STRESS_FROM_END_MATCH: str = "fil_stress_from_end_match"
FIL_RHYTHM_SIMILARITY: str = "fil_rhythm_similarity"
FIL_STRESSED_SYLLABLE_ALINE: str = "fil_stressed_syllable_aline"
FIL_POST_TONIC_ALINE: str = "fil_post_tonic_aline"
PROSODY_COLUMNS: tuple[str, ...] = (
    FIL_STRESS_FROM_END_MATCH,
    FIL_RHYTHM_SIMILARITY,
    FIL_STRESSED_SYLLABLE_ALINE,
    FIL_POST_TONIC_ALINE,
)

_VOWELS = frozenset("aeiouɔɛɪʊəɐɑæʌɜɚɝᵻ")
_PRIMARY = "ˈ"
_SECONDARY = "ˌ"
_LENGTH = "ː"
_DEFAULT_STRESS_FROM_END = 2
_NO_VOWEL_PLACEHOLDER = "ə"


@dataclass(frozen=True)
class Stress:
    """Where a word's stress falls and the sound of its stressed part.

    Attributes:
        from_end: Stressed syllable counted from the end (1 is final), or 0 with no vowel.
        pattern: One digit per syllable, with 1 on the stressed syllable.
        syllable: Transcription of the stressed syllable.
        post_tonic: Transcription from the stressed vowel to the end of the word.
    """

    from_end: int
    pattern: str
    syllable: str
    post_tonic: str


def _segments(ipa: str) -> tuple[str, list[tuple[int, int, bool]]]:
    """Strip stress marks and locate each vowel nucleus.

    Args:
        ipa: Transcription that may contain stress marks and spaces.

    Returns:
        The transcription without marks, and each nucleus as (start, end, stressed).

    """
    text: list[str] = []
    nuclei: list[list] = []
    marked = in_nucleus = False
    for char in ipa.replace(" ", ""):
        if char in (_PRIMARY, _SECONDARY):
            marked = char == _PRIMARY
            in_nucleus = False
        elif char in _VOWELS:
            if in_nucleus:
                nuclei[-1][1] = len(text) + 1
            else:
                nuclei.append([len(text), len(text) + 1, marked])
                marked = False
            text.append(char)
            in_nucleus = True
        elif char == _LENGTH:
            if in_nucleus:
                nuclei[-1][1] = len(text) + 1
            text.append(char)
        else:
            text.append(char)
            in_nucleus = False
    return "".join(text), [(a, b, stressed) for a, b, stressed in nuclei]


def stress_of(ipa: str) -> Stress:
    """Read a stress-marked transcription.

    The rightmost mark is used, since a multi-word core has one per word. A word with
    no mark takes the default penult, as Filipino words do.

    Args:
        ipa: Stress-marked transcription of a core name.

    Returns:
        The word's Stress.

    """
    text, nuclei = _segments(ipa)
    if not nuclei:
        fallback = text or _NO_VOWEL_PLACEHOLDER
        return Stress(0, "", fallback, fallback)
    marked = [i for i, nucleus in enumerate(nuclei) if nucleus[2]]
    count = len(nuclei)
    from_end = count - marked[-1] if marked else min(_DEFAULT_STRESS_FROM_END, count)
    k = max(count - from_end, 0)
    start_at = nuclei[k][0]
    # A consonant cluster between two vowels gives its last consonant to the next syllable.
    start = 0 if k == 0 else max(nuclei[k - 1][1], start_at - 1)
    end = len(text) if k == count - 1 else max(nuclei[k][1], nuclei[k + 1][0] - 1)
    pattern = "".join("1" if i == k else "0" for i in range(count))
    return Stress(from_end, pattern, text[start:end], text[start_at:])


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings.

    Args:
        a: First string.
        b: Second string.

    Returns:
        The edit distance.

    """
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def stress_position_match(a: Stress, b: Stress) -> int:
    """Check whether two words stress the same syllable, counted from the end.

    Args:
        a: First word's stress.
        b: Second word's stress.

    Returns:
        1 if both have a vowel and the positions match, 0 otherwise.

    """
    return int(a.from_end == b.from_end and a.from_end > 0)


def rhythm_similarity(a: Stress, b: Stress) -> float:
    """Edit similarity of two stress patterns.

    Args:
        a: First word's stress.
        b: Second word's stress.

    Returns:
        Similarity from 0 to 1, or 1 when both patterns are empty.

    """
    longest = max(len(a.pattern), len(b.pattern))
    if not longest:
        return 1.0
    return 1 - _edit_distance(a.pattern, b.pattern) / longest
