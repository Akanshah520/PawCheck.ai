"""Tests for the run log. They write to a temporary folder, never to eval/runs.csv."""
import csv

from pawcheck.runlog import save_run, summarise


def state(corrections=(), used_ai=True, verdict="avoid"):
    return {"used_ai": used_ai, "verdict": verdict, "corrections": list(corrections)}


def test_rows_are_added_and_never_overwritten(tmp_path):
    path = tmp_path / "eval" / "runs.csv"
    save_run('onion, "raw"?', state(), "a", "chat", path)
    save_run("kutte ko pyaz", state(verdict=None), "a", "chat", path)
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["message"] for row in rows] == ['onion, "raw"?', "kutte ko pyaz"]
    assert rows[1]["verdict"] == "asked or no verdict"


def test_totals_are_kept_apart_by_source(tmp_path):
    path = tmp_path / "eval" / "runs.csv"
    save_run("1", state(["food: AI missed onion", "food: AI missed garlic"]), "a", "chat", path)
    save_run("2", state(), "a", "chat", path)
    save_run("3", state(used_ai=False), "a", "chat", path)  # no AI, so not counted
    save_run("4", state(["emergency: AI missed it"]), "b", "evaluation", path)
    assert summarise(path) == [
        "chat: guards corrected the AI in 1 of 2 messages",
        "  food: 2",
        "evaluation: guards corrected the AI in 1 of 1 messages",
        "  emergency: 1",
    ]
