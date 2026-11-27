"""
Lab 02 (code de départ) : effet de la quantization (Q4_K_M vs Q8_0) sur la mémoire, la vitesse et la qualité.
Complétez les TODO, puis lancez `python check.py`.
Interroge Ollama via son API compatible OpenAI, décodage glouton (température 0).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bench_utils import (  # noqa: F401  (TODO 3)
    agreement,
    is_correct,
    summarize,
    wilson_interval,
)

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
VARIANTS = sys.argv[1:] or ["qwen2.5:0.5b-instruct-q4_K_M", "qwen2.5:0.5b-instruct-q8_0"]
QUESTIONS = json.loads((HERE / "questions.json").read_text())
client = OpenAI(base_url=f"{OLLAMA}/v1", api_key="ollama")  # Ollama ignore la clé


def loaded_size(model: str) -> int | None:
    """Taille en mémoire du modèle chargé, d'après /api/ps (poids + cache KV + tampons)."""
    with urllib.request.urlopen(f"{OLLAMA}/api/ps", timeout=5) as r:
        for m in json.load(r).get("models", []):
            if m["name"] == model:
                return m["size"]
    return None


def run(model: str) -> dict:
    # Échauffement : charge le modèle en mémoire (le premier appel inclut le chargement)
    client.chat.completions.create(model=model, messages=[{"role": "user", "content": "ok"}], max_tokens=1)
    answers, ttfts, tps, correct = [], [], [], 0
    for item in QUESTIONS:
        start = time.perf_counter()
        first, text, usage = None, [], None
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": item["q"]}],
            # TODO 1 : quelle température pour comparer deux variantes sans que le hasard s'en mêle ?
            temperature=1.0,
            max_tokens=32,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                first = first or time.perf_counter()
                text.append(chunk.choices[0].delta.content)
            if chunk.usage:
                usage = chunk.usage  # noqa: F841  (utilisé au TODO 2)
        end = time.perf_counter()  # noqa: F841  (utilisé au TODO 2)
        answer = "".join(text).strip()
        answers.append(answer)
        correct += is_correct(answer, item["a"])
        if first:
            ttfts.append(first - start)
            # TODO 2 : débit de génération (tokens/s) APRÈS le premier token, ajouté à `tps`.
            # Indice : (usage.completion_tokens - 1) tokens générés entre `first` et `end`.
    # TODO 3 : intervalle de confiance à 95 % de l'exactitude (fonction fournie dans bench_utils)
    low, high = 0.0, 1.0
    return {"model": model, "memory_bytes": loaded_size(model), "accuracy": correct / len(QUESTIONS),
            "accuracy_ci95": [round(low, 3), round(high, 3)],
            **summarize(ttfts, tps), "answers": answers}


results = [run(v) for v in VARIANTS]
for r in results:
    mem = f"{r['memory_bytes'] / 1e6:.0f} Mo" if r["memory_bytes"] else "?"
    print(f"{r['model']:<32} mémoire {mem:>8} · exactitude {r['accuracy']:.0%} · "
          f"[IC95 {r['accuracy_ci95'][0]:.0%}–{r['accuracy_ci95'][1]:.0%}] · TTFT p50 {r['ttft_p50_ms']:.0f} ms · {r['tokens_per_s_median']:.1f} tokens/s")
if len(results) == 2:
    agree = agreement(results[0]["answers"], results[1]["answers"])
    print(f"Réponses identiques entre les deux variantes : {agree:.0%}")
    (a_lo, a_hi), (b_lo, b_hi) = results[0]["accuracy_ci95"], results[1]["accuracy_ci95"]
    overlap = a_lo <= b_hi and b_lo <= a_hi
    print("Les intervalles se chevauchent : l'écart d'exactitude n'est PAS concluant." if overlap
          else "Les intervalles sont disjoints : l'écart est probablement réel.")
    for i, (a, b) in enumerate(zip(results[0]["answers"], results[1]["answers"], strict=True)):
        if a.strip().lower() != b.strip().lower():
            print(f"  ≠ {QUESTIONS[i]['q'][:50]!r}\n      {a[:60]!r}\n      {b[:60]!r}")
summary = {"variants": results}
if len(results) == 2:
    summary["agreement"] = round(agreement(results[0]["answers"], results[1]["answers"]), 3)
(HERE / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
