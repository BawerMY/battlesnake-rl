# Run 1

The only training run so far. The raw records are `data/run1_train_log.jsonl` and `data/run1_gate.jsonl`.

## Settings

- **Compute:** Modal L4, 1,536 self-play slots, about 4.5k–6.5k games/h at steady state. The early rate was higher.
- **Cost:** about $1.30/h in total. It was modelled as `usd_per_hour = 0.80 + 0.377 + 0.128` (GPU, CPU, memory).
- **Budget argument:** `budget_usd=28.0`, because about $1 had already gone on benchmarks. The hard cap is $30
  overall.
- **Planned length:** first 50k games, then 100k after the user said "continue training up to 100k".

## Timeline (UTC)

| When | Event |
|---|---|
| Dec 16 21:06 | Run started; Gen0 imitation trained ($0.08) |
| Dec 16 22:50 | Gen1 (10k games, $2.26) |
| Dec 16 ~23:00 | **Cancelled**: a local interrupt killed the `modal run --detach` client. About 900 games were lost |
| Dec 17 01:22 | Resumed from 10k |
| Dec 17 07:59 | Gen5; **stopped at 50k** as planned ($10.92) |
| Dec 17 09:39 | Resumed (the user asked for 100k) |
| Dec 17 13:38 | Gen7 (70k, $16.11) |
| Dec 17 15:42 | **Cancelled**: the PC shut down and the Modal client died with it. The snakes were offline about 6.5 h |
| Dec 17 22:07 | Resumed from 76,167 games, this time through `deploy` + `spawn` |
| Dec 17 23:07 | Gen8 (80k, $19.14) |
| Dec 18 01:21 | Gen9 (90k, $22.06) |
| Dec 18 03:34 | Gen10; **stopped at max_games = 100,000**, run total **$24.96** |
| Dec 18 ~08:50 | The user decided to stop at Gen10. Modal app and gate stopped |

## Results per generation

- **vs scripted:** 200 games against the fixed scripted field.
- **vs best:** 400 games against 3 copies of the best model at the time. It is promoted if the mean is at least 0.10.
- **±** is one standard error.
- Under the [place score](architecture.md#rules-and-score), an equal snake averages 0 and finishes first 25%.

| Gen | Ckpt | $ at ckpt | vs scripted mean | first % | vs best (opponent) | mean ± se | first % | game length (turns) | Promoted |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 000000 | 0.08 | 0.197 | 44.0 | — | — | — | — | yes (baseline) |
| 1 | 010000 | 2.26 | 0.522 | 62.0 | Gen0 | +0.280 ± 0.035 | 38.8 | 110 | **yes** |
| 2 | 020000 | 4.53 | 0.592 | 67.5 | Gen1 | −0.043 ± 0.036 | 23.0 | 122 | no |
| 3 | 030000 | 6.66 | 0.595 | 67.5 | Gen1 | −0.032 ± 0.035 | 22.0 | 119 | no |
| 4 | 040000 | 8.78 | 0.580 | 64.5 | Gen1 | +0.092 ± 0.035 | 25.5 | 131 | no |
| 5 | 050000 | 10.91 | 0.655 | 69.5 | Gen1 | +0.177 ± 0.035 | 32.3 | 135 | **yes** |
| 6 | 060000 | 13.39 | 0.882 | 88.5 | Gen5 | +0.422 ± 0.037 | 55.3 | 159 | **yes** |
| 7 | 070000 | 16.11 | 0.898 | 93.5 | Gen6 | +0.312 ± 0.038 | 49.5 | 176 | **yes** |
| 8 | 080000 | 19.14 | 0.867 | 91.5 | Gen7 | +0.202 ± 0.038 | 38.8 | 205 | **yes** |
| 9 | 090000 | 22.06 | 0.865 | 91.0 | Gen8 | +0.055 ± 0.037 | 29.0 | 186 | no |
| 10 | 100000 | 24.95 | **0.907** | **95.0** | Gen8 | +0.200 ± 0.037 | 40.8 | 205 | **yes (current best)** |

## What it shows

- **The head-to-head "vs best" gate is the most reliable measure of strength.** The scripted benchmark stopped
  telling generations apart from Gen6 onward, with every one scoring 0.87–0.91.
- Gen2 to Gen4 stalled just after Gen1. From Gen5 onward, every promotion was a big step.
- Games against the best model got longer (110 → 205 turns), so the opponents got harder to kill. Games against
  the scripted snakes got shorter (~111 → ~96 turns), because those snakes were beaten faster.
- Gen10 still beat Gen8 by +0.20, so further training would probably still help. About $4 of the cap is left, enough
  for about 14k more games (one more generation).
