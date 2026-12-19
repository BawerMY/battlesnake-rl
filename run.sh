#!/usr/bin/env bash
# Build the Rust core and start the Battlesnake server with the trained networks.
#   ./run.sh                 # serves on 0.0.0.0:8765
#   PORT=9000 ./run.sh       # other port
# Needs: uv (https://docs.astral.sh/uv/) and a Rust toolchain (https://rustup.rs).
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8765}"
HOST="${HOST:-0.0.0.0}"
THINK_MS="${THINK_MS:-200}"
THREADS="${THREADS:-4}"

uv sync
uv run maturin develop --release -m crates/bscore/Cargo.toml

# /       = best network (Gen10)
# /genN   = checkpoint N (models/checkpoints/ckpt_{N*10000}.onnx)
# /viz    = live view of the network and the search
exec uv run python -m bsrl.server \
  --model models/best.onnx \
  --ckpt-dir models/checkpoints \
  --host "$HOST" --port "$PORT" \
  --think-ms "$THINK_MS" --threads "$THREADS"
