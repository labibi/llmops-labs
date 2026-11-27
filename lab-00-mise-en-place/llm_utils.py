"""Fonctions utilitaires du lab 00 (testables sans réseau)."""

from __future__ import annotations

import os
import re
from pathlib import Path

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),          # clés de type OpenAI / LiteLLM réelles
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),           # Groq
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),         # Google
]


def load_env(path: Path) -> dict[str, str]:
    """Lecture minimale d'un fichier .env (clé=valeur, commentaires ignorés)."""
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def gateway_settings(env: dict[str, str] | None = None) -> tuple[str, str]:
    """URL et clé de la passerelle : variables d'environnement, sinon valeurs de la stack locale."""
    env = env if env is not None else dict(os.environ)
    base = env.get("LLM_BASE_URL", "http://localhost:4000/v1").rstrip("/")
    key = env.get("LLM_API_KEY") or env.get("LITELLM_MASTER_KEY") or "sk-litellm-change-me"
    return base, key


def find_secrets(text: str) -> list[str]:
    """Repère des chaînes qui ressemblent à de vraies clés d'API (pour l'audit du dépôt)."""
    hits: list[str] = []
    for pattern in SECRET_PATTERNS:
        hits.extend(m.group(0)[:8] + "…" for m in pattern.finditer(text))
    return hits


def tokens_per_second(completion_tokens: int, total_s: float, ttft_s: float) -> float:
    """Débit de génération : tokens de sortie divisés par le temps après le premier token."""
    gen = total_s - ttft_s
    return completion_tokens / gen if gen > 0 else 0.0
