"""Checks the memory strategies without a model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory import build_context, named_steps, tokens  # noqa: E402
from run_memory import token_f1  # noqa: E402

TRAJ = [{"action": f"move {'left' if i % 2 else 'right'}", "observation": f"room {i} " + "wall " * 60}
        for i in range(60)]
TRAJ[17]["observation"] = "You found the golden key under the red carpet. " + "wall " * 40


def test_named_steps_reads_single_steps_ranges_and_pairs():
    assert named_steps("What happened at Step 8?", 60) == [7, 8, 9]
    assert named_steps("Between steps 10-12 the agent ...", 60) == [9, 10, 11, 12, 13]
    assert named_steps("In steps 47 and 48 ...", 60) == [46, 47, 48, 49]
    assert named_steps("No step numbers here", 60) == []


def test_every_strategy_respects_the_budget_and_keeps_order():
    for s in ("recent", "bm25", "embed", "hybrid", "hybrid+steps"):
        ctx = build_context(s, "Where was the golden key found?", TRAJ, 600, {})
        assert tokens(ctx) <= 600 + 60, s
        nums = [int(n) for n in __import__("re").findall(r"^Step (\d+)", ctx, __import__("re").M)]
        assert nums == sorted(nums), s


def test_retrieval_finds_the_relevant_step_and_recent_does_not():
    assert "golden key" in build_context("bm25", "Where was the golden key found?", TRAJ, 600, {})
    assert "golden key" not in build_context("recent", "Where was the golden key found?", TRAJ, 600, {})


def test_steps_option_adds_the_named_step():
    ctx = build_context("recent+steps", "What did the agent find at Step 17?", TRAJ, 600, {})
    assert "golden key" in ctx


def test_token_f1():
    assert token_f1("the key was under the carpet", "the key was under the carpet") == 1.0
    assert token_f1("nothing", "the key") == 0.0
