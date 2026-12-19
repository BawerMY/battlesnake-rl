# Battlesnake RL wiki

Project knowledge base. It's kept in git so it outlasts chat sessions, the scratchpad and `runs/`, which git ignores.
Last updated **2026-12-18**.

| Page | What's in it |
|---|---|
| [overview.md](overview.md) | What the project is, its status, the key numbers |
| [architecture.md](architecture.md) | Rules, network, inputs and outputs, search, training loop, gating, server |
| [run1.md](run1.md) | The only training run: settings, timeline, cost, results per generation |
| [arena.md](arena.md) | The arena account, the published snakes, their looks, the publish history |
| [operations.md](operations.md) | Runbook: start, stop and resume everything, and where things live |
| [decisions.md](decisions.md) | Decisions made with the user, and why |
| [incidents.md](incidents.md) | What went wrong and what we learned |
| [data/](data/) | Raw records copied out of `runs/` and Modal (see below) |

## Raw data (`docs/data/`)

| File | Source | Content |
|---|---|---|
| `run1_gate.jsonl` | `runs/run1_gate.log` | One JSON line per gated checkpoint (vs scripted, vs best, promoted) |
| `run1_gate_state.json` | `runs/run1/gate.json` | Gate state: current best and the result for every checkpoint, including Gen0 |
| `run1_train_log.jsonl` | Modal volume `bsrl:run1/log.jsonl` | Full training log: progress, checkpoints, resumes, stops, $ spent |
| `arena_published.txt` | `runs/arena_published.txt` | Snakes currently on the arena (gen, arena id, name) |
| `arena_deleted.txt` | `runs/arena_published_old_deleted.txt` | Every arena snake id that was deleted |

Model files (`runs/run1/checkpoints/ckpt_XXXXXX.onnx` and `.pt`, 21 MB) are **not** in git. A second copy is on the
Modal volume `bsrl` under `run1/checkpoints/`. Back them up separately if they matter.
