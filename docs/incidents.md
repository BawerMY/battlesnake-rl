# Incidents and lessons

## Training cancelled when the local client died (Dec 16 ~23:00, Dec 17 15:42)

- **What happened:** `modal run --detach` still cancelled the run when the local process died. The first time it was
  a Ctrl-C, and the second time the PC shut down. About 900 games were lost the first time. Both times the run
  resumed from the last state, which is saved every 10 minutes.
- **Fix:** run `modal deploy bsrl/modal_app.py` first, then start training with `Function.from_name(...).spawn(...)`.
  That way it doesn't depend on this PC.

## Home PC offline about 6.5 h (Dec 17)

- **What happened:** the snake server and the gate were down, so every arena snake timed out in every game.
- **Fix:** after a reboot, restart the server (and the gate, if training) by hand. The user had the spoiled arena
  snakes deleted and created again.

## Arena rate limit (Dec 18 01:32–03:00)

- **What happened:** the arena returned HTTP 429 "Rate exceeded" after about 4–5 page loads. Gen9 was published late,
  and its arena test was never run.
- **Fix:** check `curl … https://arena.battlesnake.com/` before sending the browser assistant, and keep page loads
  low.

## Arena timeouts with 11 snakes (Dec 18)

- **What happened:** with every generation on the arena, up to 44 moves could run at once on one CPU, and a move took
  up to 405 ms before the network round trip. The arena limit is 500 ms.
- **Fix:** only 2 snakes are kept on the arena now, and their moves take about 215 ms. A lighter setting is available
  if needed (see [arena.md](arena.md#timeouts)).

## Gen1–Gen9 deleted when the user meant "disable" (Dec 18)

- **What happened:** the user said "keep only gen 0 and 10". Claude chose to delete the others rather than deactivate
  them. The user's correction ("disable them from matchmaking") arrived after all 9 delete requests had gone out.
- **Lesson:** when "remove", "keep only" or "disable" doesn't say whether to delete, choose the reversible action
  or ask first. The user decided not to recreate them.

## Same colour for Gen0 and Gen10 (Dec 18)

- **What happened:** the `COLORS` palette has 10 entries, and its index is `(n+1) % 10`, so Gen10 got Gen0's red.
- **Fix:** each live snake now has its own entry in the `STYLES` table.

## `pkill -f` killed my own shell

- **What happened:** pattern-matching kills also matched the command line of the shell running them.
- **Fix:** kill by PID, which you can get from `ss -ltnp | grep :8765`.

## Snake server down, so both snakes timed out (Dec 18)

- **What happened:** the server was started with `nohup` and died after the 09:08 arena recreation. The cause isn't
  in the log. Nothing restarted it, so every arena move failed.
- **Fix:** it now runs as the systemd user service `bsrl-server` with `Restart=always`. Tested with `kill -9`, and it
  was back within seconds. The user had both snakes deleted and recreated again: DummyOnPurpose
  `2bb2cfa1-5804-4fc0-9123-12b05a42d676`, HopefullyNotDummy `19c521f8-5aea-4d5b-8063-e5c2c67c073e`.
  Both passed 17/17 arena tests.
