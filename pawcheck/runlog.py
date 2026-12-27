"""Save our own test chats to eval/runs.csv, one row per message.

Only the terminal chat and the evaluation use this. The web app doesn't, because
visitors' messages are not ours to keep.

See the totals:  python -m pawcheck.runlog
"""
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

RUNS_FILE = Path(__file__).resolve().parent.parent / "eval" / "runs.csv"
COLUMNS = ["time", "source", "chat_id", "message", "used_ai", "verdict", "corrections"]


def save_run(message, state, chat_id, source, path=RUNS_FILE):
    """Add one row. Messages without corrections count too, or we'd have no total."""
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(COLUMNS)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"), source, chat_id, message,
            state["used_ai"], state["verdict"] or "asked or no verdict",
            " | ".join(state["corrections"]),
        ])


def summarise(path=RUNS_FILE):
    """Return the totals for each source as lines of text."""
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    lines = []
    for source in sorted({row["source"] for row in rows}):
        read_by_ai = [r for r in rows if r["source"] == source and r["used_ai"] == "True"]
        corrected = [r for r in read_by_ai if r["corrections"]]
        lines.append(f"{source}: guards corrected the AI in {len(corrected)} "
                     f"of {len(read_by_ai)} messages")
        # "food: AI missed onion" -> "food"
        kinds = Counter(c.split(":")[0] for r in corrected for c in r["corrections"].split(" | "))
        lines += [f"  {kind}: {count}" for kind, count in kinds.most_common()]
    return lines


if __name__ == "__main__":
    if RUNS_FILE.exists():
        print("\n".join(summarise()))
    else:
        print("No runs saved yet. Chat with PawCheck first:  python -m pawcheck.chat")
