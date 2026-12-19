# Battlesnake RL

AlphaZero-style self-play for Battlesnake, **standard 4-player rules on 11×11** (no hazards).
Rust core (engine, encoder, DUCT search, self-play pool) exposed to Python via PyO3, PyTorch training on Modal,
ONNX models served by a Python HTTP server on the home PC.

**Project wiki: [`docs/`](docs/README.md)** (overview, architecture, run1 results, arena, runbook, decisions, incidents,
raw data in `docs/data/`). Keep it up to date when state changes: new gens, arena changes, decisions, incidents.

## Layout

- `crates/bscore/` — Rust core: `game.rs` (rules, `score()` by placing), `encode.rs` (inputs), `search.rs` (DUCT + PUCT),
  `pool.rs` (batched self-play), `replay.rs`, `scripted.rs` (scripted opponents), `py.rs` (Python bindings), `tests.rs`.
- `bsrl/model.py` — b6c64 ResNet (policy over 3 relative moves + one value per snake).
- `bsrl/train.py` — self-play + training loop; resumes from `/vol/<run>/state.pt` + `replay.bin`.
- `bsrl/modal_app.py` — Modal app `bsrl` (function `train`, L4 GPU, volume `bsrl`).
- `bsrl/gate.py` — local gating: each new checkpoint vs 3 copies of current best (400 games, promote if mean ≥ 0.10)
  + 200 games vs scripted snakes. Writes `runs/<run>/best.onnx`.
- `bsrl/server.py` — Battlesnake server. `/genN` = checkpoint N×10k, `/best` = current best, `/viz` = live search
  visualiser (`viz.py`, `viz.html`). Per-gen arena look in `STYLES`.
- `bsrl/match.py`, `bsrl/onnxnet.py` — local matches, ONNX inference.
- `tools/conformance.py` — rules conformance checks.
- `runs/` — local artifacts (not in git): `run1/checkpoints/ckpt_XXXXXX.onnx`, `run1/best.onnx`, logs,
  `arena_published.txt` (gen → arena id → name).

Score convention: by finishing place 1st +1, 2nd +⅓, 3rd −⅓, 4th −1. An equal-strength snake averages 0 and wins 25%.

## Commands

```bash
# snake server = systemd user service `bsrl-server` (0.0.0.0:8765, --think-ms 200 --threads 4, Restart=always, starts at boot;
# public at https://battlesnake.bawer-my.com via the user's Nginx Proxy Manager). Don't also start it by hand.
systemctl --user status bsrl-server        # restart: systemctl --user restart bsrl-server

# gate watcher (only needed while training produces checkpoints)
setsid nohup uv run python -m bsrl.gate --run run1 --every 300 >> runs/run1_gate.log 2>&1 < /dev/null &

# training on Modal — deploy + spawn (survives this PC; `modal run --detach` does NOT)
uv run modal deploy bsrl/modal_app.py
uv run python -c 'import modal; modal.Function.from_name("bsrl","train").spawn("run1", dict(max_games=110000, budget_usd=28.0, usd_per_hour=0.80+0.377+0.128, n_slots=1536))'
uv run modal volume get bsrl run1/log.jsonl -      # live training log
uv run modal app stop bsrl -y                      # stop everything on Modal
```

## Rules for working here

- **Budget: $30 hard cap on Modal.** Never change payment or plans on Modal or the arena.
- Port **8000** is the user's Downtify app and **8080** is qbittorrent: never use them.
- Start long-lived processes with `setsid nohup … < /dev/null &`. Kill them by PID (`ss -ltnp | grep :8765`), never
  `pkill -f`/`pgrep -f` (they match your own shell).
- The server restarts itself (systemd). After a PC reboot only the gate (if training) must be restarted by hand.
- Arena (arena.battlesnake.com, account BawerMY) is edited through the T3 assistant thread "Approve Modal CLI login",
  which has a signed-in browser. The arena returns 429 after ~4–5 page loads; check `curl -s -o /dev/null -w "%{http_code}" https://arena.battlesnake.com/` first.
- Commit only when the user asks.

## Current state (2026-12-18)

- Training **stopped by the user at Gen10** (100k self-play games). Spend ≈ $26 of $30 ($24.96 run + ~$1 benchmarks).
  Modal app stopped, gate stopped, auto-publish scheduled task disabled.
- Best = Gen10. Promotion chain: Gen0 → 1 → 5 → 6 → 7 → 8 → 10. Gen10: 0.91 mean / 95% wins vs scripted; +0.20 vs Gen8.
- Arena: only two snakes, both active on Standard 11×11:
  - **DummyOnPurpose** = `/gen0` (amber, silly/curled)
  - **HopefullyNotDummy** = `/gen10` (blue, shades/bolt)
  Gen1–Gen9 are local only (served at `/genN`, not on the arena — the user said not to recreate them).
- Timeouts: arena move limit is 500 ms incl. network. 11 snakes playing at once pushed moves to ~400 ms locally;
  2 snakes stay ~215 ms. Lighter fallback if needed: `--think-ms 150 --threads 1`.
