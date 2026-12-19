# Architecture

## Rules and score

- Standard Battlesnake rules, 4 snakes, 11×11, no hazards. `crates/bscore/src/game.rs` implements them, and
  `tools/conformance.py` checks them.
- **The score is set by finishing place:** 1st = +1, 2nd = +⅓, 3rd = −⅓, 4th = −1 (`score()` in `game.rs`).
  A snake of equal strength averages 0 and finishes first 25% of the time. Every "mean score" in this wiki uses this
  scale.

## Network (`bsrl/model.py`)

- A pre-activation ResNet with KataGo-style global pooling: **6 blocks × 64 channels** (b6c64).
- **Input:** 11 planes on a 21×21 grid centred on the snake's head and rotated to its heading, plus a vector of 5
  global values.
- **Policy:** 3 relative moves (left, straight, right).
- **Value:** one value per snake (4). The user approved this input and output design on 2026-12-16.

## Search (`crates/bscore/src/search.rs`)

- Decoupled UCT with PUCT priors. Each snake picks its move independently at every joint node.
- **Self-play:** 64 simulations on 25% of moves (the "full" moves, used as policy targets) and 16 on the rest.
- **Moves are chosen** with a visit-based mix (`best_move(mixed=True)`).
- **Live server:** search runs until the time budget is spent (`--think-ms 200`), capped at `--max-sims 2000`.

## Training (`bsrl/train.py`, `bsrl/modal_app.py`)

- **Gen0 (imitation):** 6,000 games of scripted-snake play, about 1.4M samples, 3,000 training steps. It is saved as
  `ckpt_000000`.
- **Self-play:**
  - 1,536 games run in parallel on the Rust `Pool`.
  - 20% of opponents are past snapshots (`p_old=0.2`).
  - Batch size 512, AdamW, LR 1e-3 with warm-up, sample reuse 4.0.
  - The replay window grows from 100k to 1M samples, at 18 samples per game.
- **Checkpoints:** one every 10k games (`ckpt_every`). Each checkpoint branch gets a short cool-down of 200 steps.
  ONNX and `.pt` files are written to the Modal volume.
- **Saving and resuming:** state is saved every 10 minutes (`state.pt` + `replay.bin`), and the run resumes from them
  automatically. Warm-up after a resume takes about 10 minutes.
- **Stops:** at `max_games`, at `budget_usd` (worked out from `usd_per_hour`), or after `max_hours=24`.
- **Modal function `train`:** L4 GPU, up to 5 retries, 24 h timeout, volume `bsrl`.

## Gating (`bsrl/gate.py`, runs on the home PC)

- Polls the Modal volume for new checkpoints (`--every 300` s) and downloads them to `runs/run1/checkpoints/`.
- For each checkpoint it plays:
  - **vs scripted:** 200 games against scripted snakes. This is a fixed benchmark.
  - **vs best:** 400 games, the new checkpoint against 3 copies of the current best. **It is promoted if the mean
    score is at least 0.10.** On promotion it is copied to `runs/run1/best.onnx`.
- Results go to `runs/run1_gate.log` and `runs/run1/gate.json`. Copies are in `docs/data/`.

## Server (`bsrl/server.py`)

- A Battlesnake API v1 HTTP server built on FastAPI and uvicorn, with ONNX Runtime on the CPU.
- **Paths:**
  - `/genN` serves `ckpt_{N*10000}.onnx`.
  - `/best` serves `best.onnx`.
  - The bare root `/` is pinned to Gen0.
  - `/viz` is a live visualiser of the search (pan and zoom, with a demo-game mode).
- Move handlers run in a thread pool, so several snakes think in parallel. Models load lazily and are cached.
  An idle model costs memory only, no CPU.
- **Arena looks** come from the `STYLES` table: colour, head, tail. Generations not listed there use the `COLORS`
  palette.
- **Time budget:** `min(think_ms, game_timeout − margin_ms)` with `margin_ms=120`. The arena timeout is 500 ms,
  and that includes the network round trip.
