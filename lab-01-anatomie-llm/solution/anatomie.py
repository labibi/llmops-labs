"""
Lab 01 : anatomie d'un LLM sur CPU (solution).

Charge Qwen2.5-0.5B-Instruct, puis mesure : paramètres, coût de tokenisation,
distribution du token suivant, cartes d'attention et taille du cache KV.
Les résultats sont écrits dans results.json, que vérifie check.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_utils import (
    count_decoder_params,
    entropy_bits,
    kv_bytes_per_token,
    overhead_ratio,
    softmax,
)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path(__file__).resolve().parents[1] / "results.json"
FR = "L'ingénieur LLMOps surveille la latence, le coût et la qualité des réponses en production."
EN = "The LLMOps engineer monitors latency, cost and answer quality in production."

torch.manual_seed(0)
results: dict = {"model": MODEL}

# ── Étape 1 : charger le modèle et compter ses paramètres ─────────────────
tok = AutoTokenizer.from_pretrained(MODEL)
# attn_implementation="eager" : nécessaire pour récupérer les poids d'attention (étape 4)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").eval()
cfg = model.config.to_dict()
real = sum(p.numel() for p in model.parameters())
formula = count_decoder_params(cfg, qkv_bias=True)
results["params"] = {"pytorch": real, "formule": formula}
print(f"Paramètres : {real:,} (formule : {formula:,})")

# ── Étape 2 : coût de la tokenisation ─────────────────────────────────────
n_fr = len(tok.encode(FR, add_special_tokens=False))
n_en = len(tok.encode(EN, add_special_tokens=False))
msgs = [{"role": "user", "content": "Bonjour"}]
templated = len(tok.apply_chat_template(msgs, add_generation_prompt=True)["input_ids"])
raw = len(tok.encode("Bonjour", add_special_tokens=False))
results["tokenisation"] = {"fr": n_fr, "en": n_en, "surcout_fr": round(overhead_ratio(n_fr, n_en), 3),
                           "template_total": templated, "template_overhead": templated - raw}
print(f"Tokens FR={n_fr} EN={n_en} (+{overhead_ratio(n_fr, n_en):.0%}) ; template : {templated - raw} tokens ajoutés")

# ── Étape 3 : distribution du token suivant ───────────────────────────────
prompt = tok.apply_chat_template([{"role": "user", "content": "Complète : la capitale de la France est"}],
                                 add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
with torch.no_grad():
    logits = model(prompt).logits[0, -1]          # logits du DERNIER token = prédiction du suivant
top = torch.topk(logits, 10)
top_logits = top.values.tolist()
dist = {}
for t in (0.5, 1.0, 1.5):
    probs = softmax(top_logits, t)                 # renormalisé sur le top-10 (approximation pédagogique)
    dist[str(t)] = {"entropie_bits": round(entropy_bits(probs), 3), "p_top1": round(probs[0], 4)}
results["next_token"] = {"top10": [tok.decode([i]) for i in top.indices.tolist()],
                         "p_top1_reel": round(torch.softmax(logits, -1)[top.indices[0]].item(), 4),
                         "temperatures": dist}
print("Top-10 :", results["next_token"]["top10"])

# ── Étape 4 : cartes d'attention et « attention sink » ────────────────────
text = "Le chat dort sur le canapé parce qu'il est fatigué après sa longue journée."
ids = tok(text, return_tensors="pt").input_ids
with torch.no_grad():
    att = model(ids, output_attentions=True).attentions  # tuple (couches) de (1, têtes, seq, seq)
# Part moyenne de l'attention dirigée vers le PREMIER token (hors 1re ligne, triviale)
sink = [a[0, :, 1:, 0].mean().item() for a in att]
uniform = sum(1 / (i + 1) for i in range(1, ids.shape[1])) / (ids.shape[1] - 1)  # référence : attention uniforme
results["attention"] = {"seq_len": ids.shape[1], "sink_par_couche": [round(s, 3) for s in sink],
                        "sink_moyen": round(sum(sink) / len(sink), 3), "reference_uniforme": round(uniform, 3)}
print(f"Attention vers le 1er token : {results['attention']['sink_moyen']:.0%} en moyenne (uniforme : {uniform:.0%})")

try:  # carte d'attention facultative (matplotlib)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [tok.decode([i]) for i in ids[0].tolist()]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(att[len(att) // 2][0].mean(0).numpy(), cmap="viridis")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title(f"Attention moyenne des têtes, couche {len(att) // 2}")
    fig.tight_layout()
    fig.savefig(OUT.parent / "attention.png", dpi=120)
except ImportError:
    pass

# ── Étape 5 : cache KV ────────────────────────────────────────────────────
per_tok = kv_bytes_per_token(cfg, 2)
results["kv_cache"] = {"octets_par_token_fp16": per_tok,
                       "go_pour_32k_tokens": round(per_tok * 32768 / 1e9, 3)}
print(f"Cache KV : {per_tok} octets/token, {results['kv_cache']['go_pour_32k_tokens']} Go pour 32 768 tokens")

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
print(f"Résultats écrits dans {OUT.name}")
