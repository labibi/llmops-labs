"""Fonctions utilitaires du lab 02 (testables sans modèle)."""

from __future__ import annotations

import re
import statistics
import unicodedata


def normalize(text: str) -> str:
    """Minuscules, sans accents ni ponctuation : « Rome. » → « rome »."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]+", " ", text).strip()


def is_correct(answer: str, expected: list[str]) -> bool:
    """Juste si l'une des réponses attendues apparaît comme mot entier dans la réponse."""
    words = normalize(answer).split()
    return any(normalize(e) in words for e in expected)


def percentile(values: list[float], p: float) -> float:
    """Percentile par interpolation linéaire (p entre 0 et 100)."""
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(ttfts: list[float], tps: list[float]) -> dict[str, float]:
    return {
        "ttft_p50_ms": round(percentile(ttfts, 50) * 1000, 1),
        "ttft_p95_ms": round(percentile(ttfts, 95) * 1000, 1),
        "tokens_per_s_median": round(statistics.median(tps), 1) if tps else 0.0,
    }


def agreement(a: list[str], b: list[str]) -> float:
    """Part des réponses identiques (après normalisation) entre deux variantes."""
    pairs = list(zip(a, b, strict=True))
    return sum(normalize(x) == normalize(y) for x, y in pairs) / len(pairs) if pairs else 0.0


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance de Wilson (95 % par défaut) pour une proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
