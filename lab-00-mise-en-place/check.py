"""
Vérification du lab 00 : la stack répond, et vos secrets sont bien protégés.
Usage : python check.py   (après avoir lancé votre script hello_llm.py)
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_utils import find_secrets, gateway_settings, load_env

STACK = HERE.parent / "_stack"


def http_ok(url: str, key: str | None = None) -> bool:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status == 200
    except (OSError, ValueError):  # URLError hérite de OSError
        return False


def main() -> int:
    env = load_env(STACK / ".env")
    base, key = gateway_settings({**env})
    origin = base.removesuffix("/v1")
    results = HERE / "results.json"
    r = json.loads(results.read_text()) if results.exists() else None

    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(STACK / ".env")],
                             capture_output=True, cwd=HERE, check=False).returncode == 0
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], capture_output=True, text=True, cwd=HERE, check=False).stdout
    leaks = [] if not staged else [s for f in staged.split() if (HERE.parents[1] / f).is_file()
                                   for s in find_secrets((HERE.parents[1] / f).read_text(errors="ignore"))]
    checks = [
        ("_stack/.env existe", (STACK / ".env").exists()),
        ("La clé LiteLLM par défaut a été changée", env.get("LITELLM_MASTER_KEY", "sk-litellm-change-me") != "sk-litellm-change-me"),
        ("_stack/.env n'est PAS suivi par git", not tracked),
        ("Aucune clé d'API dans les fichiers indexés (git add)", not leaks),
        ("LiteLLM est vivant (/health/liveliness)", http_ok(f"{origin}/health/liveliness")),
        ("La clé est acceptée (/v1/models)", http_ok(f"{base}/models", key)),
        ("results.json produit par votre script", r is not None),
        ("L'appel simple renvoie un usage (tokens)", bool(r and r["usage"]["completion"] > 0)),
        ("Le streaming renvoie l'usage et un TTFT mesuré",
         bool(r and r["stream"]["usage_completion"] and 0 < r["stream"]["ttft_ms"] < r["stream"]["total_ms"])),
    ]
    ok = True
    for label, passed in checks:
        print(("✔ " if passed else "✘ ") + label)
        ok &= passed
    if leaks:
        print("  Secrets suspects :", ", ".join(leaks))
    print("\nLab validé ✅" if ok else "\nCertains critères ne sont pas remplis (voir README, section Dépannage).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
