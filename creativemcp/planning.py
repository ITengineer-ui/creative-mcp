"""Pure planning helpers: sizes, video chunking, narration split, time estimates."""
from __future__ import annotations

import re

ASPECTS = {"1:1": (1024, 1024), "16:9": (1344, 768), "9:16": (768, 1344), "4:3": (1152, 864), "3:4": (864, 1152)}
QUALITY = {"draft": {"steps": 12, "scale": 0.75}, "normal": {"steps": 28, "scale": 1.0},
           "high": {"steps": 40, "scale": 1.0}}
WORDS_PER_SECOND = 2.5


def size(aspect: str, quality: str = "normal") -> tuple[int, int]:
    if aspect not in ASPECTS:
        raise ValueError(f"aspect must be one of {sorted(ASPECTS)}")
    w, h = ASPECTS[aspect]
    s = QUALITY[quality]["scale"]
    return (int(w * s) // 64 * 64, int(h * s) // 64 * 64)  # model-friendly multiples of 64


def chunks(seconds: float, limit: float = 10.0, min_last: float = 3.0) -> list[float]:
    """Split a long take into clips the video model can render; avoid a uselessly short last clip."""
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    n = max(1, -(-int(seconds * 1000) // int(limit * 1000)))
    parts = [limit] * (n - 1) + [round(seconds - limit * (n - 1), 3)]
    if n > 1 and parts[-1] < min_last:        # rebalance: 10 + 10 + 1  ->  7 + 7 + 7
        parts = [round(seconds / n, 3)] * n
    return parts


def split_narration(text: str, parts: list[float]) -> list[str]:
    """Give each clip a share of the sentences proportional to its length (never cutting a sentence)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s.strip()]
    total_words = sum(len(s.split()) for s in sentences) or 1
    targets = [p / sum(parts) * total_words for p in parts]
    out, i = [], 0
    for k, target in enumerate(targets):
        taken, words = [], 0
        while i < len(sentences) and (words < target * 0.8 or not taken or k == len(targets) - 1):
            if k < len(targets) - 1 and taken and words + len(sentences[i].split()) > target * 1.3:
                break
            taken.append(sentences[i])
            words += len(sentences[i].split())
            i += 1
        out.append(" ".join(taken))
    return out


def speech_seconds(text: str) -> float:
    return round(len(text.split()) / WORDS_PER_SECOND, 1)


def estimate(kind: str, seconds: float = 0, quality: str = "normal", people: int = 0) -> float:
    """Rough GPU time - only used for queue ETAs; tune to your hardware."""
    base = {"image": 25, "edit": 30, "video_per_s": 18, "speech_per_s": 0.2}[kind if kind != "video" else "video_per_s"]
    mult = {"draft": 0.5, "normal": 1.0, "high": 1.8}[quality]
    if kind == "video":
        return round(seconds * base * mult + 25 * len(chunks(seconds)) + 15 * people)
    return round(base * mult + 10 * people)
