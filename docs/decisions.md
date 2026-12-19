# Decisions

These were made with the user. Don't re-open them unless the user does.

| Date | Decision | Why / notes |
|---|---|---|
| Dec 16 | Standard 4-player rules, 11×11 | The main competitive format |
| Dec 16 | AlphaZero-style (search + ResNet) instead of plain PPO | Simultaneous-move search works well in Battlesnake |
| Dec 16 | Stack: Rust core + PyTorch + ONNX server | Self-play speed; the CPU-only home PC can serve the models |
| Dec 16 | Decoupled UCT; the Albatross approach was dropped | Simpler, and good enough for this budget |
| Dec 16 | Train on Modal (per-second billing), budget $10–30, **$30 hard cap** | The user rejected the $300–8k plans |
| Dec 16 | Input and output design: head-centred, rotated 21×21 planes, 3 relative moves, one value per snake | Accepted by the user |
| Dec 16 | Bootstrap with imitation of a scripted snake (Gen0) | A cheap start instead of random play |
| Dec 16 | Checkpoint ("generation") every 10k games, gated on the home PC | Gating there is free |
| Dec 16 | Stop automatically at 50k games and wait for the user | Replaced the $5/$10/$20 stops |
| Dec 16 | Permanent URL `battlesnake.bawer-my.com`, one path per generation | Replaced the Cloudflare quick tunnel, whose URL kept changing |
| Dec 16 | Publish each new generation to the arena with matchmaking on | Done by a scheduled task, now disabled |
| Dec 17 | Continue training up to 100k games | Asked by the user |
| Dec 17 | Delete all arena snakes and create them again after the outage | Their records were spoiled by timeouts |
| Dec 18 | **Stop at Gen10** | About $4 of headroom left; the user may resume later |
| Dec 18 | Keep only Gen0 and Gen10 on the arena; Gen1–9 stay local only, **don't recreate them** | Fewer timeouts, and a clear before-and-after |
| Dec 18 | Keep the server settings (`--think-ms 200 --threads 4`) | The user didn't want them changed |
| Dec 18 | Arena names DummyOnPurpose (Gen0) and HopefullyNotDummy (Gen10), each with its own look | Asked by the user |

## Standing rules

- Never type the user's Google password, and never change payment or plans on any site.
- Commit or push only when the user asks.
- Keep the user's email address private.
- "Disable" means switch off matchmaking, **not** delete. If a request is unclear, ask before doing anything that
  can't be undone.
