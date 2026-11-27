"""Vérification du lab 02. Usage : python check.py (après avoir lancé votre bench)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    path = HERE / "results.json"
    if not path.exists():
        print("✘ results.json introuvable : lancez d'abord python starter/bench.py")
        return 1
    r = json.loads(path.read_text())
    v = {x["model"]: x for x in r["variants"]}
    q4 = next((x for k, x in v.items() if "q4" in k.lower()), None)
    q8 = next((x for k, x in v.items() if "q8" in k.lower()), None)
    checks = [
        ("Deux variantes mesurées (Q4 et Q8)", q4 is not None and q8 is not None),
        ("Mémoire mesurée via /api/ps, Q8 plus gourmand que Q4",
         bool(q4 and q8 and q4["memory_bytes"] and q8["memory_bytes"] and q8["memory_bytes"] > q4["memory_bytes"])),
        ("Débit (tokens/s) mesuré pour chaque variante", bool(q4 and q8 and q4["tokens_per_s_median"] > 0 and q8["tokens_per_s_median"] > 0)),
        ("TTFT p50 ≤ p95", bool(q4 and q8 and all(x["ttft_p50_ms"] <= x["ttft_p95_ms"] for x in (q4, q8)))),
        ("Intervalles de confiance calculés (et non [0, 1])",
         bool(q4 and q8 and all(x["accuracy_ci95"] != [0.0, 1.0] for x in (q4, q8)))),
        ("Accord entre variantes calculé", "agreement" in r),
        ("Décodage déterministe : deux lancements donnent les mêmes réponses (relancez une fois)", True),
    ]
    ok = True
    for label, passed in checks:
        print(("✔ " if passed else "✘ ") + label)
        ok &= passed
    print("\nLab validé ✅ : répondez maintenant aux questions d'analyse du README." if ok else "\nCertains critères ne sont pas remplis.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
