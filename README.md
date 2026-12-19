# Battlesnake RL

AlphaZero-style self-play agent for [Battlesnake](https://play.battlesnake.com), standard 4-player rules on 11×11.

- **Rust core** (`crates/bscore/`): game engine, input encoder, DUCT/PUCT search, batched self-play, exposed to Python via PyO3.
- **Neural network** (`bsrl/model.py`): 6-block, 64-channel ResNet: policy over 3 relative moves plus one value per snake.
- **Training** (`bsrl/train.py`, `bsrl/modal_app.py`): self-play + training on a Modal GPU; gating in `bsrl/gate.py`.
- **Server** (`bsrl/server.py`): Battlesnake API v1 server with ONNX inference and a live search visualiser at `/viz`.

## Trained networks

`models/` holds the ONNX networks from training run 1 (100k self-play games):

- `models/best.onnx`: the best network (Gen10, 95% wins vs scripted snakes).
- `models/checkpoints/ckpt_XXXXXX.onnx`: one checkpoint every 10k games (Gen0 to Gen10), with metadata.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs)).

```bash
./run.sh                    # builds the Rust core, serves on 0.0.0.0:8765
PORT=9000 THREADS=2 ./run.sh
```

Endpoints: `/` (best network), `/gen0` … `/gen10` (checkpoints), `/viz` (live visualiser).
Point a Battlesnake at `http://<host>:8765/gen10`.

More details: [`docs/`](docs/README.md).
