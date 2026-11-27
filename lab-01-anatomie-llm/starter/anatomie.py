"""
Lab 01 : anatomie d'un LLM sur CPU (code de départ).

Complétez les TODO numérotés, puis lancez `python check.py`.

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
from lab_utils import (  # noqa: F401  (count_decoder_params et kv_bytes_per_token servent aux TODO 1 et 5)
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
# TODO 1 : comptez les paramètres de deux façons :
#   - real : en sommant p.numel() sur model.parameters()
#   - formula : avec count_decoder_params(cfg, qkv_bias=...) (Qwen2.5 a-t-il des biais sur Q, K, V ?)
real = 0
formula = 0
results["params"] = {"pytorch": real, "formule": formula}
print(f"Paramètres : {real:,} (formule : {formula:,})")

# ── Étape 2 : coût de la tokenisation ─────────────────────────────────────
# TODO 2 : comptez les tokens de FR et EN (sans tokens spéciaux), puis le nombre total de tokens
# produits par le chat template pour le seul message utilisateur « Bonjour » (add_generation_prompt=True).
# Indice : avec transformers 5.x, apply_chat_template(...) tokenisé renvoie un dict avec "input_ids".
msgs = [{"role": "user", "content": "Bonjour"}]
n_fr = 0
n_en = 0
templated = 0
raw = len(tok.encode("Bonjour", add_special_tokens=False))
results["tokenisation"] = {"fr": n_fr, "en": n_en, "surcout_fr": round(overhead_ratio(n_fr, max(n_en, 1)), 3),
                           "template_total": templated, "template_overhead": templated - raw}
print(f"Tokens FR={n_fr} EN={n_en} (+{overhead_ratio(n_fr, max(n_en, 1)):.0%}) ; template : {templated - raw} tokens ajoutés")

# ── Étape 3 : distribution du token suivant ───────────────────────────────
prompt = tok.apply_chat_template([{"role": "user", "content": "Complète : la capitale de la France est"}],
                                 add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
with torch.no_grad():
    # TODO 3 : récupérez les logits de la DERNIÈRE position (forme : [vocab_size])
    logits = torch.zeros(model.config.vocab_size)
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
# TODO 4 : pour chaque couche a (forme [1, têtes, seq, seq]), calculez la part moyenne d'attention
# que les positions 1..seq-1 donnent au token 0 (moyenne sur les têtes et les positions).
sink = [0.0 for a in att]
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
# TODO 5 : taille du cache KV par token en FP16 (2 octets), avec la fonction de lab_utils
per_tok = 0
results["kv_cache"] = {"octets_par_token_fp16": per_tok,
                       "go_pour_32k_tokens": round(per_tok * 32768 / 1e9, 3)}
print(f"Cache KV : {per_tok} octets/token, {results['kv_cache']['go_pour_32k_tokens']} Go pour 32 768 tokens")

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
print(f"Résultats écrits dans {OUT.name}")
