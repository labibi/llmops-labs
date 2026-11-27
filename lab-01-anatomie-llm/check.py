"""
Vérification automatique du lab 01.
Usage : python check.py            (vérifie results.json produit par votre script)
        python check.py --run      (lance d'abord starter/anatomie.py)
Code de sortie 0 si tous les critères sont remplis.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_PARAMS = 494_032_768          # total publié pour Qwen2.5-0.5B-Instruct
EXPECTED_KV = 2 * 24 * 2 * 64 * 2      # 2 × couches × têtes KV × head_dim × 2 octets = 12 288


def main() -> int:
    if "--run" in sys.argv:
        subprocess.run([sys.executable, str(HERE / "starter" / "anatomie.py")], check=True)
    path = HERE / "results.json"
    if not path.exists():
        print("✘ results.json introuvable : lancez d'abord votre script (ou python check.py --run).")
        return 1
    r = json.loads(path.read_text())
    checks = [
        ("Comptage PyTorch = total publié", r["params"]["pytorch"] == EXPECTED_PARAMS),
        ("La formule retrouve exactement le même total", r["params"]["formule"] == EXPECTED_PARAMS),
        ("Le français coûte plus de tokens que l'anglais", r["tokenisation"]["fr"] > r["tokenisation"]["en"] > 0),
        ("Le chat template ajoute des tokens", r["tokenisation"]["template_overhead"] > 5),
        ("Distribution du token suivant cohérente (p_top1 réel entre 0 et 1)", 0 < r["next_token"]["p_top1_reel"] <= 1),
        ("La température augmente l'entropie",
         r["next_token"]["temperatures"]["0.5"]["entropie_bits"] < r["next_token"]["temperatures"]["1.5"]["entropie_bits"]),
        ("Attention sink détecté (bien au-dessus d'une attention uniforme)",
         r["attention"]["sink_moyen"] > 2 * r["attention"]["reference_uniforme"]),
        ("Cache KV par token correct (12 288 octets en FP16)", r["kv_cache"]["octets_par_token_fp16"] == EXPECTED_KV),
    ]
    ok = True
    for label, passed in checks:
        print(("✔ " if passed else "✘ ") + label)
        ok &= passed
    print("\nLab validé ✅" if ok else "\nCertains critères ne sont pas remplis.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
