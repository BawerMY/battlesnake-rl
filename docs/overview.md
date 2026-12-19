# Overview

An experiment to teach a Battlesnake through AlphaZero-style self-play reinforcement learning on a small budget.

- **Game:** the standard Battlesnake ruleset, 4 players, 11×11 board, no hazards.
- **Approach:** a ResNet with policy and value heads, plus Decoupled UCT (DUCT) search. It starts by imitating a
  scripted snake (Gen0) and then improves through self-play.
- **Stack:** a Rust core (rules engine, encoder, search, batched self-play) behind PyO3, PyTorch training on
  [Modal](https://modal.com) on an L4 GPU, and an ONNX model server on the home PC.
- **Budget:** $10–30, with **$30 as a hard cap**.

## Status (2026-12-18)

- **Training stopped at Gen10** after 100,000 self-play games. The user chose to stop there for now.
- **Spend:** $24.96 for run1, plus about $1 of earlier GPU benchmarks, so about **$26 of $30**.
- **Best model:** Gen10 (`ckpt_100000`). Against the scripted snakes it scores 0.907 on average and finishes first
  95% of the time. Against Gen8, the previous best, it scores +0.20 on average.
- **Arena:** two snakes are live, DummyOnPurpose (Gen0) and HopefullyNotDummy (Gen10). See [arena.md](arena.md).
- **Running:** only the local snake server. The Modal app is stopped, the gate watcher is stopped, and the
  auto-publish scheduled task is disabled.

## How strength grew

The best model changed Gen0 → Gen1 → Gen5 → Gen6 → Gen7 → Gen8 → **Gen10**. Gen2, Gen3, Gen4 and Gen9 didn't beat
the best model of their time. Each newer best still beat the one before it by a clear margin, so training hadn't
stopped paying off when it was halted. The full table is in [run1.md](run1.md).
