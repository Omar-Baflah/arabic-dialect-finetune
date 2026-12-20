"""Tests for the data-preparation helpers (no GPU or model downloads needed)."""
import importlib.util
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("prepare", ROOT / "01_prepare_dataset.py")
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


def test_clean_removes_invisible_marks_and_tatweel_but_keeps_hamza():
    text = "‏أبـــي​  أروح﻿"
    assert prepare.clean(text) == "أبي أروح"
    assert prepare.clean("مدرسة إلى") == "مدرسة إلى"


def test_is_junk_filters_length_and_boilerplate():
    assert prepare.is_junk("قصير")
    assert prepare.is_junk("اضغط هنا عشان تشوف الموضوع كامل")
    assert not prepare.is_junk("وش رايك نروح البر بكرة")
    assert prepare.is_junk(" ".join(["كلمة"] * (prepare.MAX_WORDS + 1)))


def test_pick_dialect():
    assert prepare.pick_dialect({"dialects": ["najdi"]}) == "najdi"
    assert prepare.pick_dialect({"dialects": ["hijazi"]}) == "hijazi"
    assert prepare.pick_dialect({"dialects": ["najdi", "hijazi"]}) == "saudi"
    assert prepare.pick_dialect({"dialects": []}) == "saudi"
    assert prepare.pick_dialect({}) == "saudi"


def test_build_adds_system_prompt_only_sometimes():
    rng = random.Random(0)
    built = [prepare.build("سؤال", "جواب", "najdi", rng, "dialogue", "x") for _ in range(400)]
    with_system = sum(ex["messages"][0]["role"] == "system" for ex in built)
    assert 0.6 < with_system / len(built) < 0.8
    assert all(ex["messages"][-1] == {"role": "assistant", "content": "جواب"} for ex in built)


def _group(user, assistant):
    example = {"messages": [{"role": "user", "content": user},
                            {"role": "assistant", "content": assistant}]}
    return [example], {prepare.norm_key(user), prepare.norm_key(assistant)}


def test_split_keeps_overlapping_windows_on_one_side():
    # a->b and b->c share utterance b, so they are one conversation.
    grouped = [_group("a", "b"), _group("b", "c"), _group("x", "y"), _group("p", "q")]
    train, val, n_clusters = prepare.split_by_conversation(grouped, random.Random(1), 0.34)

    assert n_clusters == 3
    assert len(train) + len(val) == 4

    def utterances(rows):
        return {m["content"] for ex in rows for m in ex["messages"]}

    assert utterances(train).isdisjoint(utterances(val))
