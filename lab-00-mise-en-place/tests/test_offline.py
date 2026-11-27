import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_utils import (
    find_secrets,
    gateway_settings,
    load_env,
    tokens_per_second,
)


def test_load_env(tmp_path):
    f = tmp_path / ".env"
    f.write_text("# commentaire\nA=1\nB='deux'\n\nC=\"trois\"\n")
    assert load_env(f) == {"A": "1", "B": "deux", "C": "trois"}
    assert load_env(tmp_path / "absent") == {}


def test_gateway_settings_priority():
    assert gateway_settings({}) == ("http://localhost:4000/v1", "sk-litellm-change-me")
    assert gateway_settings({"LITELLM_MASTER_KEY": "sk-a", "LLM_API_KEY": "sk-b", "LLM_BASE_URL": "http://x/v1/"}) == ("http://x/v1", "sk-b")


def test_find_secrets():
    assert find_secrets("GROQ_API_KEY=gsk_" + "a" * 30)
    assert not find_secrets("LITELLM_MASTER_KEY=sk-litellm-change-me")


def test_tokens_per_second():
    assert tokens_per_second(100, 3.0, 1.0) == 50
    assert tokens_per_second(10, 1.0, 1.0) == 0.0
