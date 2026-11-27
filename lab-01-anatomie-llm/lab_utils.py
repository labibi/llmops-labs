"""Fonctions utilitaires du lab 01 (sans dépendance lourde : testables en CI)."""

from __future__ import annotations

import math
from typing import Any


def count_decoder_params(cfg: dict[str, Any], qkv_bias: bool = False) -> int:
    """Nombre de paramètres d'un decoder-only de type Llama/Qwen à partir de son config.json."""
    h = cfg["hidden_size"]
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads", heads)
    head_dim = cfg.get("head_dim") or h // heads
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    attn = h * heads * head_dim + 2 * h * kv_heads * head_dim + heads * head_dim * h
    if qkv_bias:
        attn += heads * head_dim + 2 * kv_heads * head_dim
    mlp = 3 * h * inter
    per_layer = attn + mlp + 2 * h
    embeddings = vocab * h
    lm_head = 0 if cfg.get("tie_word_embeddings", False) else vocab * h
    return layers * per_layer + embeddings + lm_head + h


def kv_bytes_per_token(cfg: dict[str, Any], bytes_per_value: int = 2) -> int:
    """Taille du cache KV par token et par séquence : 2 × couches × têtes KV × head_dim × octets."""
    heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    return 2 * cfg["num_hidden_layers"] * cfg.get("num_key_value_heads", heads) * head_dim * bytes_per_value


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Softmax stable numériquement, avec température (> 0)."""
    if temperature <= 0:
        raise ValueError("temperature doit être > 0 (utilisez argmax pour le glouton)")
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def entropy_bits(probs: list[float]) -> float:
    """Entropie de Shannon en bits."""
    return -sum(p * math.log2(p) for p in probs if p > 0)


def overhead_ratio(n_a: int, n_b: int) -> float:
    """Surcoût relatif de a par rapport à b (0.5 = +50 %)."""
    return n_a / n_b - 1
