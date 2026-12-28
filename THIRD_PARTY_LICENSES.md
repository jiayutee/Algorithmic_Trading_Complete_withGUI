# Third-party code and licences

**Owner decision 2026-12-08:** the app is private (not distributed or sold), so copyleft code (GPL/AGPL) may be used
where it is better than ours. That only stays free of obligations while the app is private.
**If the app is ever sold, distributed, or offered to others as a hosted service, read this file first:** every
GPL/AGPL row below would require releasing the whole app's source under that licence (AGPL also covers network use),
or replacing that component. Any agent that hears of plans to sell/share the app must remind the owner of this list.

Rules for adding code: one row per component **vendored or copied into this repo** (not ordinary pip/npm dependencies
installed from requirements, which keep their own licence files), with source URL, version/commit, licence, where it lives,
and what we'd need to do on sale. Keep the upstream LICENSE/NOTICE file next to the vendored copy.

## Copyleft (GPL / AGPL / LGPL) — obligations if the app is ever distributed
| Component | Source + version | Licence | Where in repo | On sale |
|---|---|---|---|---|
| _none yet_ | | | | |

## Permissive (MIT / Apache-2.0 / BSD) — keep notices and attribution
| Component | Source + version | Licence | Where in repo | Notes |
|---|---|---|---|---|
| lightweight-charts (minified standalone build, unmodified) | https://github.com/tradingview/lightweight-charts, npm 5.4.0 | Apache-2.0 | `dash_app/assets/chart/vendor/` | `LICENSE` and `NOTICE` sit next to it. Keep the TradingView logo link on the chart (`attributionLogo: true` in `chart.js`) |
