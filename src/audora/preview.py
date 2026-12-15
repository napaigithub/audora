"""Fair A/B listening: bring the louder of two versions down to the quieter one's loudness."""
from __future__ import annotations

import math

import numpy as np

from audora.audio import Audio
from audora.loudness import integrated_lufs


def loudness_matched_pair(original: Audio, mastered: Audio) -> tuple[Audio, Audio]:
    """Return (original, mastered) at equal integrated loudness. Never boosts either one."""
    lo, lm = integrated_lufs(original), integrated_lufs(mastered)
    if not (math.isfinite(lo) and math.isfinite(lm)):
        return original, mastered
    if lo > lm:
        original = original.replace(original.samples * np.float32(10.0 ** ((lm - lo) / 20.0)))
    elif lm > lo:
        mastered = mastered.replace(mastered.samples * np.float32(10.0 ** ((lo - lm) / 20.0)))
    return original, mastered
