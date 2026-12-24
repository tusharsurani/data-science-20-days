"""Pick, check and record daily projects.

Usage: roadmap.py next | check DAY | record DAY | readme
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRESS = ROOT / "progress.json"
IST = timezone(timedelta(hours=5, minutes=30))
REQUIRED = ["README.md", "requirements.txt", "INTERVIEW.md", "src/main.py", "results/metrics.json"]
MAX_BYTES = 10 * 1024 * 1024


def load_plan():
    return json.loads((ROOT / "plan.json").read_text(encoding="utf-8"))


def load_progress():
    return json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}


def today():
    return datetime.now(IST).date().isoformat()


def folder(item):
    return f"projects/day-{item['day']:02d}-{item['slug']}"


def pick_next():
    done = load_progress()
    item = next((p for p in load_plan() if str(p["day"]) not in done), None)
    scheduled = os.environ.get("GITHUB_EVENT_NAME") == "schedule"
    if item is None:
        print("All projects are complete.")
        out = {"build": "false"}
    elif scheduled and today() in done.values():
        print("Today's project is already published.")
        out = {"build": "false"}
    else:
        print(f"Next: day {item['day']} - {item['title']}")
        out = {"build": "true", "day": item["day"], "folder": folder(item), "title": item["title"]}
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.writelines(f"{k}={v}\n" for k, v in out.items())


def check(day):
    path = ROOT / folder(load_plan()[day - 1])
    problems = [f"missing {name}" for name in REQUIRED if not (path / name).is_file()]
    if not list(path.glob("tests/**/test_*.py")):
        problems.append("missing tests/test_*.py")
    for f in path.rglob("*"):
        parts = f.relative_to(path).parts
        if f.is_file() and parts[0] != "data" and f.stat().st_size > MAX_BYTES:
            problems.append(f"file over 10 MB: {f.relative_to(path)}")
    if not problems:
        json.loads((path / "results/metrics.json").read_text(encoding="utf-8"))
    if problems:
        sys.exit("Project check failed:\n- " + "\n- ".join(problems))
    print("Project check passed.")


def write_readme():
    done = load_progress()
    rows = []
    for p in load_plan():
        finished = done.get(str(p["day"]))
        title = f"[{p['title']}]({folder(p)})" if finished else p["title"]
        rows.append(f"| {p['day']} | {title} | {p['level']} | {p['skills']} | {finished or 'Planned'} |")
    text = (
        "# 20 Days of Data Science\n\n"
        "Twenty projects that progress from data exploration to an end-to-end ML platform.\n\n"
        f"**Progress: {len(done)} / {len(load_plan())}**\n\n"
        "| Day | Project | Level | Skills | Published |\n| --- | --- | --- | --- | --- |\n"
        + "\n".join(rows)
        + "\n\n## About\n\nFirst versions are generated with Claude Code by a scheduled GitHub workflow, "
        "then reviewed and extended by the repository owner. Setup steps are in [SETUP.md](SETUP.md).\n"
    )
    (ROOT / "README.md").write_text(text, encoding="utf-8")


def record(day):
    done = load_progress()
    done[str(day)] = today()
    PROGRESS.write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    write_readme()


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "next":
        pick_next()
    elif command == "check":
        check(int(sys.argv[2]))
    elif command == "record":
        record(int(sys.argv[2]))
    elif command == "readme":
        write_readme()
    else:
        sys.exit(__doc__)
