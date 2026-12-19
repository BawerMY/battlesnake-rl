# Operations runbook

Run commands from the repo root. Start long-lived processes with `setsid nohup … < /dev/null &` so that
an interrupted shell can't kill them.

Before any of this, never use port **8000** (the user's Downtify app) or **8080** (qbittorrent).

## Snake server (always on while the snakes are on the arena)

It runs as the systemd **user** service `bsrl-server` (`~/.config/systemd/user/bsrl-server.service`), with
`Restart=always`. Linger is on, so it starts at boot and comes back after a crash. Settings: `--think-ms 200 --threads 4`.
Output is appended to `runs/server.log`.

```bash
systemctl --user status bsrl-server     # is it up?
systemctl --user restart bsrl-server    # restart (e.g. after code changes)
systemctl --user stop bsrl-server       # stop (it will not come back until start/reboot)
```

- **Check it:** `curl https://battlesnake.bawer-my.com/gen10` should return JSON with `"version":"gen10"`.
- **Latency test:** play full 4-snake games through the public URL with the official CLI:
  `./tools/bscli/battlesnake play -W 11 -H 11 -g standard -t 500 --name a --url https://battlesnake.bawer-my.com/gen0 --name b --url https://battlesnake.bawer-my.com/gen10 ... --output game.jsonl`
  and read the per-snake `latency` fields. On Dec 18, moves took a median of 204 ms and at most 244 ms.
- **Don't** also start it by hand with `nohup`, because port 8765 would then be taken twice.
- **After a reboot:** the server starts by itself. Check it with `systemctl --user is-active bsrl-server`.

## Training on Modal

```bash
uv run modal deploy bsrl/modal_app.py
uv run python -c 'import modal; modal.Function.from_name("bsrl","train").spawn("run1",
  dict(max_games=110000, budget_usd=28.0, usd_per_hour=0.80+0.377+0.128, n_slots=1536))'
```

- **Resuming:** training continues from `/vol/run1/state.pt` and `replay.bin`. Raise `max_games` past the current
  count (100,000), and keep `budget_usd` such that the total stays under **$30**. Warm-up takes about 10 minutes.
- **Use `deploy` + `spawn`.** Don't use `modal run --detach`: it gets cancelled when the local client dies.
- **Live log:** `uv run modal volume get bsrl run1/log.jsonl -`
- **Is anything running?** `uv run modal app list` shows the `bsrl` app; check its tasks column.
- **Stop everything:** `uv run modal app stop bsrl -y`
- **Login:** the Modal CLI is installed with `uv tool install modal`. The token is in `~/.modal.toml`.

## Gate (only while training produces checkpoints)

```bash
setsid nohup uv run python -m bsrl.gate --run run1 --every 300 >> runs/run1_gate.log 2>&1 < /dev/null &
```

It downloads new checkpoints from the volume, gates them and updates `runs/run1/best.onnx`. The server reloads a
model when its file changes. After a gen is promoted, copy the new lines from `runs/run1_gate.log` into
`docs/data/run1_gate.jsonl`, and add the generation's row to [run1.md](run1.md).

## Publishing a new generation to the arena

1. Check that `https://battlesnake.bawer-my.com/genN` responds and that `/genN/move` returns a move.
2. Check the arena isn't rate-limiting (the curl check in [arena.md](arena.md)).
3. Ask the assistant thread "Approve Modal CLI login" to create the snake with the URL, public, region Europe,
   active on Standard. It should run the arena test, and must not touch payment, plans or other snakes.
4. Record it in `runs/arena_published.txt`, `docs/data/arena_published.txt` and [arena.md](arena.md).

## Where things live

| Thing | Location |
|---|---|
| Checkpoints (ONNX + .pt) | `runs/run1/checkpoints/` (local, ignored by git) and Modal volume `bsrl:run1/checkpoints/` |
| Current best | `runs/run1/best.onnx` (= Gen10) |
| Training state | Modal volume `bsrl:run1/state.pt`, `replay.bin` |
| Logs | `runs/server.log`, `runs/run1_gate.log`, Modal `run1/log.jsonl` (copies in `docs/data/`) |
| Claude project memory | `~/.claude/projects/-home-bawer-battlesnake-rl/memory/` |
