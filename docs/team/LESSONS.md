# Lessons
One line per lesson: `date · role · rule (and why) · source PR`. Every role reads this first. A lesson that recurs 3 times moves into the role prompt or CLAUDE.md.

2026-12-08 · all · Never append to a long running note; overwrite a short status instead (old Notion rows grew to 5-10 KB and were re-read every night) · #62
2026-12-08 · all · Never spend money without the owner's explicit OK: no paid APIs or services, no extra/overage usage; subscription tokens only (owner rule) · #66
2026-12-08 · engineer, researcher · In the cloud, api.binance.com is geo-blocked (HTTP 451): use data-api.binance.vision (same /api/v3 market-data endpoints: klines incl. taker-buy volume, aggTrades) and data.binance.vision (daily zip archives); both allowed in the Default cloud environment, free, no key · #66
2026-12-09 · engineer · State shared between the asyncio loop and `asyncio.to_thread` workers needs a lock, and a long-running loop must catch per-iteration errors, or one race silently kills the service · #70
2026-12-14 · all · Only the nightly lead (brief/debrief) edits a BOARD row that another open PR also edits; other PRs say the row change in the PR body instead (#70 and #75 both conflicted with the debrief on the T11 row) · #75
2026-12-21 · lead, all · In docs-only PRs describe a key or live-trading setting in words, never by its variable name: `scripts/pr_risk.py` matches the name, makes the PR HIGH, it cannot auto-merge and goes stale (debrief #86) · #86
2026-12-28 · professor, all · When a PR changes a status (answered, done, pending), search for every other place that states it and update them in the same PR; add Markdown table rows with no blank line before them, or they render as raw text (#98 left Q16 "Open" and two rows outside the table) · #98
2027-01-02 · researcher, engineer · A bar does not always end at start + interval: the last hourly bar of a US stock session starts 15:30 New York and ends 16:00. Test any "known at the close" rule on stock sessions as well as crypto (#107 put 16:10 earnings news on a bar that had already closed) · #107
