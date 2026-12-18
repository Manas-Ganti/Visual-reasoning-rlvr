"""The supervised baseline's data: balanced classes, the env's own prompt, a one-word
reply. A baseline that trains on a prompt different from the one GRPO and the eval
use would be measuring the wrong thing."""

import json
import sys
from collections import Counter

import pytest
from PIL import Image

sys.path.insert(0, ".")
from env import prompts
from env.environment import InvestigationEnv
from training import sft_direct


@pytest.fixture
def manifest(tmp_path):
    rows = []
    for i in range(10):
        label = 1 if i < 3 else 0               # 3 AI, 7 REAL: imbalanced on purpose
        p = tmp_path / f"i{i}.png"
        Image.new("RGB", (64, 64), (i * 20, 10, 10)).save(p)
        rows.append({"id": f"s{i}", "file_name": str(p), "label": label,
                     "split": "train" if i < 9 else "test"})
    m = tmp_path / "manifest.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in rows))
    return str(m)


def _env(manifest):
    return InvestigationEnv(manifest_path=manifest, shuffle=False, mode="direct")


def test_train_indices_exclude_other_splits(manifest):
    env = _env(manifest)
    idx = sft_direct.train_indices(env)
    assert 9 not in idx and len(idx) == 9


def test_balance_equalises_classes_and_drops_nothing(manifest):
    env = _env(manifest)
    idx = sft_direct.balance_indices(sft_direct.train_indices(env), env.records, seed=1)
    labels = Counter(int(env.records[i]["label"]) for i in idx)
    assert labels[0] == labels[1] == 6                      # 6 REAL in train, AI repeated up to 6
    assert set(idx) >= set(sft_direct.train_indices(env))   # every original image is present


def test_balance_is_deterministic_and_needs_both_classes(manifest):
    env = _env(manifest)
    tr = sft_direct.train_indices(env)
    assert sft_direct.balance_indices(tr, env.records, 3) == sft_direct.balance_indices(tr, env.records, 3)
    only_real = [i for i in tr if int(env.records[i]["label"]) == 0]
    with pytest.raises(ValueError):
        sft_direct.balance_indices(only_real, env.records)


def test_conversations_use_the_environments_own_prompt_and_a_one_word_reply(manifest):
    env = _env(manifest)
    convs = sft_direct.build_conversations(env, [0, 4])      # index 0 is AI, 4 is REAL
    for c, word in zip(convs, ("AI", "REAL")):
        sys_text = c["messages"][0]["content"][0]["text"]
        assert sys_text == prompts.direct_system_prompt(env.domain)
        assert c["messages"][1]["content"][1]["text"] == prompts.DIRECT_USER_TEXT
        reply = c["messages"][-1]
        assert reply["role"] == "assistant" and reply["content"][0]["text"] == word
        assert len(c["images"]) == 1


def test_refuses_an_investigate_mode_env(manifest):
    env = InvestigationEnv(manifest_path=manifest, shuffle=False)
    with pytest.raises(ValueError):
        sft_direct.build_conversations(env, [0])
