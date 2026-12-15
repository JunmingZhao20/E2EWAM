"""Check expected episode coverage and report success by benchmark."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from episodes import missing_instruction


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def count(expected, results):
    successes = sum(results.get(uid) is True for uid in expected)
    completed = sum(uid in results for uid in expected)
    total = len(expected)
    rate = 100 * successes / total if completed == total and total else None
    return {"successes": successes, "completed": completed, "expected": total, "percent": rate}


def summarize(expected, records):
    plan = {row["uid"]: row for row in expected}
    if len(plan) != len(expected) or not plan:
        raise ValueError("Expected a nonempty list of unique episode IDs")
    seen = Counter(row["uid"] for row in records)
    errors = [row for row in records if "error" in row]
    valid = {
        row["uid"]: row["success"]
        for row in records
        if row["uid"] in plan and seen[row["uid"]] == 1 and "error" not in row
    }
    if any(type(result) is not bool for result in valid.values()):
        raise ValueError("Each episode must have a boolean success value or an error")

    missing = sorted(plan.keys() - seen.keys())
    unexpected = sorted(seen.keys() - plan.keys())
    duplicates = sorted(uid for uid, n in seen.items() if n > 1)
    groups = {}
    for field in ("suite", "task", "category"):
        members = defaultdict(list)
        for uid, row in plan.items():
            if field in row:
                members[row[field]].append(uid)
        if members:
            groups[field] = {key: count(ids, valid) for key, ids in members.items()}
    overall = count(plan, valid)
    complete = not (missing or unexpected or duplicates or errors)
    if not complete:
        overall["percent"] = None
    return {
        "complete": complete,
        "overall": overall,
        "groups": groups,
        "missing": missing,
        "unexpected": unexpected,
        "duplicates": duplicates,
        "errors": errors,
    }


def summarize_run(directory):
    run = json.loads((directory / "run.json").read_text())
    expected = read_rows(directory / "expected.jsonl")
    if len(expected) != run["expected"]:
        raise ValueError(f"Incomplete episode plan in {directory}")
    records = read_rows(directory / "episodes.jsonl")
    if run["benchmark"] == "robotwin":
        tasks = {row["uid"]: row["task"] for row in expected}
        for trial in records:
            uid = trial["uid"]
            if (
                uid in tasks
                and "error" not in trial
                and missing_instruction(trial.get("instruction"), tasks[uid])
            ):
                trial.pop("success", None)
                trial["error"] = "Missing task instruction"
    summary = summarize(expected, records)
    summary.update(benchmark=run["benchmark"], mode=run["mode"])
    if run.get("workers_finished") is False and "error" not in run:
        run["error"] = "Not all evaluation processes exited successfully"
    if "error" in run:
        summary["errors"].append({"error": run["error"]})
        summary["complete"] = False
        summary["overall"]["percent"] = None
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.results.glob("*/run.json"))
    if not paths:
        parser.error("Expected one subdirectory per evaluation mode")
    print("Mode\tSuccesses\tCompleted\tExpected\tSuccess rate")
    incomplete = False
    for path in paths:
        summary = summarize_run(path.parent)
        total = summary["overall"]
        rate = f"{total['percent']:.2f}%" if summary["complete"] else "incomplete"
        print(
            f"{summary['mode']}\t{total['successes']}\t{total['completed']}\t{total['expected']}\t{rate}"
        )
        incomplete |= not summary["complete"]
    if incomplete:
        raise SystemExit("See summary.json for coverage and execution errors")


if __name__ == "__main__":
    main()
