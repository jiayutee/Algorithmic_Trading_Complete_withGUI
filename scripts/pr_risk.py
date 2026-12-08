"""Risk tier of a change, from the paths it touches (docs/proposals/agent_team.md section 3).

The tier decides who may merge: LOW = the Reviewer agent may auto-merge after green CI and review;
MEDIUM = the owner merges; HIGH = the owner merges after a Risk Officer review. The highest tier of
any changed file wins, and a diff that mentions a live-trading setting is always HIGH.

Usage:
    python scripts/pr_risk.py --pr 62            # reads the PR's files with `gh api`
    git diff --name-only origin/main | python scripts/pr_risk.py   # paths on stdin
Prints one JSON line: {"tier": ..., "reasons": [...]}. Exit code 0 = LOW, 1 = MEDIUM, 2 = HIGH.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys

REPO = "jiayutee/Algorithmic_Trading_Complete_withGUI"
ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

# Checked first: any match makes the file HIGH.
HIGH_PATTERNS = [
    "brokers/*", "core/execution/*", "core/trading_status.py",
    "docs/PHASE_*", "training_ground/results/*",
    "requirements*.txt", ".env*", "config/*", "scripts/execution.env",
]
# Then: a match makes the file LOW. Anything else is MEDIUM.
LOW_PATTERNS = [
    "docs/*", "tests/*", "dash_app/*", "ui/*",
    "core/design_tokens.py", "core/ui_options.py",
]
# Text in an added/removed diff line that always means HIGH.
HIGH_TEXT = re.compile(r"LIVE_TRADING_ENABLED|LIVE_DRY_RUN|kill_switch|execution_guard|API_KEY|SECRET")


def tier_for_path(path: str) -> str:
    if any(fnmatch.fnmatch(path, p) for p in HIGH_PATTERNS):
        return "HIGH"
    if any(fnmatch.fnmatch(path, p) for p in LOW_PATTERNS):
        return "LOW"
    return "MEDIUM"


def classify(paths: list[str], patches: dict[str, str] | None = None) -> dict:
    """Return {"tier", "reasons"} for a set of changed paths (and optional per-file patch text)."""
    patches = patches or {}
    tier, reasons = "LOW", []
    if not paths:
        return {"tier": "MEDIUM", "reasons": ["no changed files found"]}
    for path in sorted(set(paths)):
        t = tier_for_path(path)
        changed = "\n".join(l for l in patches.get(path, "").splitlines() if l[:1] in "+-")
        if HIGH_TEXT.search(changed):
            t = "HIGH"
            reasons.append(f"{path}: diff mentions a live-trading/secret setting")
        if t != "LOW":
            reasons.append(f"{path}: {t}")
        if ORDER[t] > ORDER[tier]:
            tier = t
    return {"tier": tier, "reasons": reasons}


def _pr_files(number: int) -> tuple[list[str], dict[str, str]]:
    paths, patches, page = [], {}, 1
    while True:
        out = subprocess.run(
            ["gh", "api", f"repos/{REPO}/pulls/{number}/files?per_page=100&page={page}"],
            check=True, capture_output=True, text=True).stdout
        batch = json.loads(out)
        for f in batch:
            paths.append(f["filename"])
            patches[f["filename"]] = f.get("patch", "")
            if f.get("previous_filename"):
                paths.append(f["previous_filename"])
        if len(batch) < 100:
            return paths, patches
        page += 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pr", type=int, help="pull request number (uses gh api)")
    args = ap.parse_args(argv)
    if args.pr:
        paths, patches = _pr_files(args.pr)
    else:
        paths, patches = [l.strip() for l in sys.stdin if l.strip()], {}
    result = classify(paths, patches)
    print(json.dumps(result))
    return ORDER[result["tier"]]


if __name__ == "__main__":
    sys.exit(main())
