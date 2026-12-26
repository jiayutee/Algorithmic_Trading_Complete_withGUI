"""Phase 10.1 slice 2: the ONE real-data run of the Kyle's lambda study.

Frozen protocol: docs/PHASE_10_1_PREREGISTRATION.md (approved 2026-12-13, amendment A1 2026-12-21). All analysis choices live
in core/kyle_lambda.py; this script only downloads the fixed window, checks the download, runs the harness once and saves it.

    python training_ground/experiments_10_1.py --check-data   # download + coverage only, no estimate
    python training_ground/experiments_10_1.py                # the run; refuses if a result file already exists

Not a trading signal: no order path, and nothing here is after costs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import kyle_lambda as kl  # noqa: E402
from core.order_flow_data import SPOT_KLINES, fetch_klines_range  # noqa: E402

RESULT_PATH = os.path.join(ROOT, "training_ground", "results", "phase_10_1_kyle_lambda.json")


def load_bars(coins=kl.COINS, start=kl.WARMUP_START, end=kl.WINDOW_END) -> tuple[dict, dict]:
    """Download every coin's hourly klines. Returns (bars for the harness, coverage report with a data hash per coin)."""
    bars, report = {}, {}
    expected = pd.date_range(start, end, freq="h")
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(lambda c: fetch_klines_range(c, start, end, "1h"), coins))
    for coin, raw in zip(coins, frames):
        if raw.empty:
            report[coin] = {"bars": 0, "expected": len(expected)}
            continue
        b = raw.rename(columns={"Close": "close", "QuoteVolume": "quote_volume", "TakerBuyQuote": "taker_buy_quote"})
        b = b[["close", "quote_volume", "taker_buy_quote"]]
        bars[coin] = b
        share = b["taker_buy_quote"] / b["quote_volume"].where(b["quote_volume"] > 0)
        report[coin] = {
            "bars": int(len(b)), "expected": int(len(expected)), "missing": int(len(expected.difference(b.index))),
            "off_grid": int(len(b.index.difference(expected))), "zero_volume": int((b["quote_volume"] <= 0).sum()),
            "first": str(b.index.min()), "last": str(b.index.max()),
            "taker_share_outside_0_1": int(((share < 0) | (share > 1)).sum()),
            "sha256": hashlib.sha256(b.to_csv().encode()).hexdigest(),
        }
    return bars, report


def _plain(o):
    """JSON-safe copy: numpy to Python, NaN to None."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_plain(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def to_payload(res: kl.Result, coverage: dict) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    return _plain({
        "phase": "10.1", "prereg": "docs/PHASE_10_1_PREREGISTRATION.md (A1 applied)",
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": commit, "source": SPOT_KLINES,
        "window": [str(kl.WINDOW_START), str(kl.WINDOW_END)], "split": str(kl.SPLIT), "n_boot": kl.N_BOOT, "seed": kl.SEED,
        "verdict": res.verdict, "verdict_line": res.verdict_line(), "sample_ok": res.sample_ok,
        "lambda_ci": res.lambda_ci, "lambda24_ci": res.lambda24_ci, "pi_ci": res.pi_ci,
        "holdout": res.holdout, "fit_for_comparison": res.fit, "holdout_rows": res.holdout_rows,
        "secondary": res.secondary, "drop_counts": res.counts, "coverage": coverage,
        "caveats": ["Not a trading signal; no costs; one venue; one two-year regime.",
                    "The sentiment control (secondary item 5) needs the Mac news store and was not run."],
    })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-data", action="store_true", help="download and report coverage only")
    args = ap.parse_args(argv)
    if not args.check_data and os.path.exists(RESULT_PATH):
        print(f"{RESULT_PATH} exists: the confirmatory run happens once (see the pre-registration).")
        return 2
    bars, coverage = load_bars()
    print(json.dumps(coverage, indent=1))
    if args.check_data:
        return 0
    panel, counts = kl.build_panel(bars)
    res = kl.run(panel, counts=counts)
    with open(RESULT_PATH, "w") as fh:
        json.dump(to_payload(res, coverage), fh, indent=1)
    print(res.verdict_line())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
