"""
Lab 00 : premier appel à la stack (code de départ)

Complétez les TODO, puis lancez `python check.py`.
App → LiteLLM (proxy compatible OpenAI) → Ollama, mesuré : TTFT, débit, tokens.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_utils import gateway_settings, load_env, tokens_per_second

STACK_ENV = Path(__file__).resolve().parents[2] / "_stack" / ".env"
MODEL = "local/qwen2.5-1.5b"   # alias défini dans _stack/litellm/config.yaml

# Variables d'environnement prioritaires, sinon le .env de la stack (LITELLM_MASTER_KEY)
base_url, api_key = gateway_settings({**load_env(STACK_ENV), **os.environ})
client = OpenAI(base_url=base_url, api_key=api_key)
model = sys.argv[1] if len(sys.argv) > 1 else MODEL

# 1. Les modèles exposés par la passerelle (des alias, pas des noms de fournisseur)
models = [m.id for m in client.models.list().data]
print("Modèles disponibles :", models)

# 2. Un appel simple : la réponse contient le texte ET l'usage (tokens facturés)
# TODO 1 : appelez client.chat.completions.create avec `model`, un message système
# (« Tu réponds en une phrase, en français. ») et la question « À quoi sert une passerelle LLM ? »,
# temperature=0.2 et max_tokens=80.
resp = None  # à remplacer
print("\nRéponse :", resp.choices[0].message.content)
print("Usage :", resp.usage.prompt_tokens, "tokens en entrée,", resp.usage.completion_tokens, "en sortie")

# 3. En streaming : on mesure le temps jusqu'au premier token (TTFT) et le débit
start = time.perf_counter()
first: float | None = None
usage = None
text = []
stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Cite trois métriques à surveiller pour une application LLM."}],
    max_tokens=120,
    # TODO 2 : activez le streaming ET demandez l'usage dans le dernier fragment
    # (paramètres stream=… et stream_options=…)
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        # TODO 3 : mémorisez l'instant du PREMIER token (une seule fois), puis ajoutez le texte à `text`
        pass
    if chunk.usage:
        usage = chunk.usage
total = time.perf_counter() - start
ttft = (first or time.perf_counter()) - start
tps = tokens_per_second(usage.completion_tokens if usage else 0, total, ttft)
print("\nStreaming :", "".join(text)[:200], "…")
print(f"TTFT = {ttft * 1000:.0f} ms · durée totale = {total * 1000:.0f} ms · débit ≈ {tps:.1f} tokens/s")

Path(__file__).resolve().parents[1].joinpath("results.json").write_text(json.dumps({
    "model": model,
    "models": models,
    "usage": {"prompt": resp.usage.prompt_tokens, "completion": resp.usage.completion_tokens},
    "stream": {"ttft_ms": round(ttft * 1000), "total_ms": round(total * 1000), "tokens_per_s": round(tps, 1),
               "usage_completion": usage.completion_tokens if usage else None},
}, ensure_ascii=False, indent=2))
print("\nRésultats écrits dans results.json")
