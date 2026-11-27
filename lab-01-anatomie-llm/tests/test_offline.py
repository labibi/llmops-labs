"""Tests sans modèle (exécutés en CI) des fonctions de lab_utils."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab_utils import (
    count_decoder_params,
    entropy_bits,
    kv_bytes_per_token,
    overhead_ratio,
    softmax,
)

QWEN_05B = {"hidden_size": 896, "num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2,
            "intermediate_size": 4864, "vocab_size": 151936, "tie_word_embeddings": True}
LLAMA_8B = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "intermediate_size": 14336, "vocab_size": 128256, "tie_word_embeddings": False}


def test_params_match_published_totals():
    assert count_decoder_params(QWEN_05B, qkv_bias=True) == 494_032_768
    assert count_decoder_params(LLAMA_8B) == 8_030_261_248


def test_kv_cache():
    assert kv_bytes_per_token(QWEN_05B) == 12_288
    assert kv_bytes_per_token(LLAMA_8B) == 131_072


def test_softmax_and_entropy():
    p = softmax([2.0, 1.0, 0.0])
    assert abs(sum(p) - 1) < 1e-9
    assert entropy_bits(softmax([2.0, 1.0, 0.0], 2.0)) > entropy_bits(p)
    assert overhead_ratio(25, 15) > 0.6
