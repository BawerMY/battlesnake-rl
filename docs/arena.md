# Arena

- **Site:** [arena.battlesnake.com](https://arena.battlesnake.com) (play.battlesnake.com redirects there).
  The account is **BawerMY**.
- **Who edits it:** the T3 assistant thread "Approve Modal CLI login", which has a signed-in browser. Never type the
  user's Google password, and never change payment or plans.
- **Rate limit:** the site returns HTTP 429 "Rate exceeded" after about 4–5 page loads. Check first with
  `curl -s -o /dev/null -w "%{http_code}" https://arena.battlesnake.com/`.
- **Public URL:** `https://battlesnake.bawer-my.com/<path>`. A Hostinger DNS A record points to the user's Nginx Proxy
  Manager (host #23), which forwards to the home PC on port 8765.

## Live snakes (since 2026-12-18 09:09 UTC)

| Name | Model | URL | Arena id | Look |
|---|---|---|---|---|
| **DummyOnPurpose** | Gen0 (imitation only) | `/gen0` | `2bb2cfa1-5804-4fc0-9123-12b05a42d676` | amber `#F4A62A`, head `silly`, tail `curled` |
| **HopefullyNotDummy** | Gen10 (best) | `/gen10` | `19c521f8-5aea-4d5b-8063-e5c2c67c073e` | royal blue `#2563EB`, head `shades`, tail `bolt` |

- **Settings:** both are public, in region Europe (Netherlands), active on the Standard 11×11 leaderboard, and passed
  17/17 checks of the arena's own test.
- **Looks:** these come from `STYLES` in `bsrl/server.py`. The arena picks up a change the next time it checks the
  snake.
- **Gen1–Gen9:** local only, at `/gen1` to `/gen9`. The user said **not** to put them back on the arena.

## History

1. **Dec 16–18:** each generation was published as "GenN" at `/genN` with matchmaking on. A T3 scheduled task did
   this automatically every 10k games. That task is now disabled.
2. **Dec 17:** the PC was off for about 6.5 h, so every snake lost all its games by timeout. At the user's request,
   all of them were deleted and created again.
3. **Dec 18, 03:00:** Gen9's arena test was skipped because of the 429 rate limit. Gen10 was published and tested
   17/17.
4. **Dec 18, about 08:55:** the user wanted only Gen0 and Gen10 left, to cut timeouts. Gen1–Gen9 were **deleted**.
   The user had meant "disable from matchmaking" (see [incidents.md](incidents.md)).
5. **Dec 18:** Gen0 was renamed DummyOnPurpose and Gen10 HopefullyNotDummy. The user then reported that Gen10
   didn't work. The server checked out fine, but both snakes were deleted and created again anyway, and both passed
   17/17. They got their own colours, because before that both were the same red.

Every deleted id is listed in `data/arena_deleted.txt`.

## Timeouts

The arena allows 500 ms per move, and that includes the round trip to the home server. Measured on Dec 18 with
`--think-ms 200 --threads 4`:

| Moves at once | Typical | Slowest |
|---|---|---|
| 1 (through the public URL) | 215 ms | 257 ms |
| 8 (about 2 snakes in games) | 209 ms | 214 ms |
| 44 (11 snakes in games) | 313 ms | **405 ms** → a timeout risk |

With only 2 snakes on the arena there's plenty of headroom. If timeouts return, `--think-ms 150 --threads 1` kept
the slowest move at 289 ms even with 44 at once. The user chose to keep the current settings.
