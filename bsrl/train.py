"""Self-play training loop: imitation head start, then DUCT self-play + training on one GPU.

Saves a checkpoint every `ckpt_every` self-play games and stops at `max_games`.
All state lives under `root` so a preempted run can resume.
"""

import copy
import glob as globmod
import json
import os
import random
import time

import numpy as np
import torch

import bscore
from bsrl.model import Infer, Net, export_onnx, losses, make_optimizer

DEFAULTS = dict(
    blocks=6,
    channels=64,
    n_slots=512,
    sims_full=64,
    sims_fast=16,
    p_full=0.25,
    p_old=0.2,
    batch=512,
    lr=1e-3,
    warmup=500,
    reuse=4.0,
    min_replay=20_000,
    window_min=100_000,
    window_max=1_000_000,
    window_per_game=18,
    ckpt_every=10_000,
    max_games=50_000,
    cooldown_steps=200,
    imit_games=6000,
    imit_every=2,
    imit_steps=3000,
    save_every_s=600,
    budget_usd=30.0,
    usd_per_hour=1.31,
    max_hours=24.0,
)


def log(root, msg, **kv):
    line = dict(t=time.time(), msg=msg, **kv)
    print(json.dumps(line), flush=True)
    with open(os.path.join(root, "log.jsonl"), "a") as f:
        f.write(json.dumps(line) + "\n")


def train_steps(model, opt, replay, n, cfg, device, amp, lr_fn, value_w=1.5):
    model.train()
    lp_sum = lv_sum = 0.0
    for _ in range(n):
        for gparam in opt.param_groups:
            gparam["lr"] = lr_fn()
        batch = replay.sample(cfg["batch"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, lp, lv = losses(model, batch, device, value_w=value_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lp_sum += float(lp)
        lv_sum += float(lv)
    model.eval()
    return lp_sum / max(n, 1), lv_sum / max(n, 1)


def save_checkpoint(root, name, model, replay, cfg, device, amp, meta):
    """Main weights (.pt) plus a cooled-down copy exported to ONNX for play."""
    ck = os.path.join(root, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": model.cfg, "meta": meta}, os.path.join(ck, f"{name}.pt"))
    cool = copy.deepcopy(model)
    if cfg["cooldown_steps"] > 0 and len(replay) >= cfg["batch"]:
        opt = make_optimizer(cool, cfg["lr"])
        k = [0]
        n = cfg["cooldown_steps"]

        def lr_fn():
            k[0] += 1
            return cfg["lr"] * (1 - k[0] / n) + 1e-5

        train_steps(cool, opt, replay, n, cfg, device, amp, lr_fn)
    cool = cool.float().eval()
    export_onnx(cool, os.path.join(ck, f"{name}.onnx"))
    with open(os.path.join(ck, f"{name}.json"), "w") as f:
        json.dump(meta, f)
    return cool


def run(root, device="cuda", commit=lambda: None, **over):
    cfg = dict(DEFAULTS)
    cfg.update(over)
    os.makedirs(root, exist_ok=True)
    amp = device == "cuda"
    torch.backends.cudnn.benchmark = True
    t_start = time.time()
    state_path = os.path.join(root, "state.pt")
    replay_path = os.path.join(root, "replay.bin")

    model = Net(cfg["blocks"], cfg["channels"]).to(device).eval()
    opt = make_optimizer(model, cfg["lr"])
    st = dict(games=0, steps=0, samples_trained=0, next_ckpt=cfg["ckpt_every"], spent_s=0.0, imitation_done=False)
    if os.path.exists(state_path):
        s = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        st.update(s["st"])
        log(root, "resumed", **st)
    replay = bscore.Replay.load(replay_path, seed=int(time.time())) if os.path.exists(replay_path) else bscore.Replay(cfg["window_min"], seed=1)

    def spent_usd():
        return (st["spent_s"] + time.time() - t_start) / 3600 * cfg["usd_per_hour"]

    def save_state():
        st_now = dict(st)
        st_now["spent_s"] = st["spent_s"] + time.time() - t_start
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "st": st_now}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        replay.save(replay_path + ".tmp")
        os.replace(replay_path + ".tmp", replay_path)
        commit()

    # ---- imitation head start (policy only) ----
    if not st["imitation_done"]:
        t0 = time.time()
        imit = bscore.Replay(4_000_000, seed=2)
        n = imit.add_scripted(cfg["imit_games"], 12345, temp=10.0, every=cfg["imit_every"])
        log(root, "imitation data", samples=n, secs=round(time.time() - t0, 1))
        iopt = make_optimizer(model, cfg["lr"])
        k = [0]
        total = cfg["imit_steps"]

        def ilr():
            k[0] += 1
            return cfg["lr"] * min(1.0, k[0] / 200) * max(0.05, 1 - k[0] / total)

        for chunk in range(0, total, 500):
            lp, _ = train_steps(model, iopt, imit, min(500, total - chunk), cfg, device, amp, ilr, value_w=0.0)
            log(root, "imitation", step=chunk + 500, policy_loss=round(lp, 4))
        del imit
        st["imitation_done"] = True
        meta = dict(games=0, kind="imitation baseline", usd=round(spent_usd(), 3), time=time.time())
        save_checkpoint(root, "ckpt_000000", model, replay, dict(cfg, cooldown_steps=0), device, amp, meta)
        save_state()
        log(root, "baseline saved", usd=round(spent_usd(), 3))

    # opponents: past checkpoints (state dicts), the newest first
    def load_old():
        files = sorted(globmod.glob(os.path.join(root, "checkpoints", "ckpt_*.pt")))
        return files

    old_model = Net(cfg["blocks"], cfg["channels"]).to(device).eval()
    old_files = load_old()
    has_old = len(old_files) > 0
    if has_old:
        old_model.load_state_dict(torch.load(random.choice(old_files), map_location=device, weights_only=False)["model"])

    infer = Infer(model, device, mode="default")
    infer_old = Infer(old_model, device, mode="default")
    pool = bscore.Pool(
        cfg["n_slots"], int(time.time()) & 0xFFFFFFFF, has_old=has_old,
        sims_full=cfg["sims_full"], sims_fast=cfg["sims_fast"], p_full=cfg["p_full"], p_old=cfg["p_old"],
    )

    def lr_fn():
        return cfg["lr"] * min(1.0, (st["steps"] + 1) / cfg["warmup"])

    last_save = time.time()
    last_log = time.time()
    games_at_log = st["games"]
    t_eval = t_train = t_prep = t_gpu = t_apply = 0.0
    rounds = 0
    lp = lv = float("nan")
    win_scores = []
    stop_reason = None
    while True:
        # --- self-play round ---
        t0 = time.time()
        planes, glob, nets = pool.prepare()
        m = len(nets)
        t_prep += time.time() - t0
        t1 = time.time()
        k = int((nets == 0).sum())  # current-net views come first
        if k == m:
            logits, values = infer(planes, glob)
        else:
            l1, v1 = infer(planes[:k], glob[:k])
            l2, v2 = infer_old(planes[k:], glob[k:])
            logits, values = np.concatenate([l1, l2]), np.concatenate([v1, v2])
        t_gpu += time.time() - t1
        t1 = time.time()
        pool.apply(logits, values)
        t_apply += time.time() - t1
        rounds += 1
        t_eval += time.time() - t0
        res = pool.results()
        for seats, scores, turns in res:
            if 1 in seats:
                win_scores.append(np.mean([s for s, c in zip(scores, seats) if c == 0]))
        st["games"] += len(res)
        pool.drain_into(replay)
        cap = int(min(cfg["window_max"], max(cfg["window_min"], cfg["window_min"] + cfg["window_per_game"] * st["games"])))
        if cap != replay.cap:
            replay.set_cap(cap)

        # --- training, keeping ~reuse x sample reuse ---
        if len(replay) >= cfg["min_replay"]:
            due = int(replay.total_added * cfg["reuse"] / cfg["batch"]) - st["steps"]
            if due > 0:
                t1 = time.time()
                n = min(due, 8)
                lp, lv = train_steps(model, opt, replay, n, cfg, device, amp, lr_fn)
                st["steps"] += n
                t_train += time.time() - t1

        # --- checkpoints every ckpt_every games ---
        if st["games"] >= st["next_ckpt"]:
            name = f"ckpt_{st['next_ckpt']:06d}"
            meta = dict(games=st["games"], steps=st["steps"], usd=round(spent_usd(), 3), time=time.time())
            save_checkpoint(root, name, model, replay, cfg, device, amp, meta)
            st["next_ckpt"] += cfg["ckpt_every"]
            old_files = load_old()
            old_model.load_state_dict(torch.load(random.choice(old_files), map_location=device, weights_only=False)["model"])
            pool.set_has_old(True)
            save_state()
            last_save = time.time()
            log(root, "checkpoint", name=name, **meta)

        now = time.time()
        if now - last_log > 60:
            gph = (st["games"] - games_at_log) / (now - last_log) * 3600
            log(
                root, "progress", games=st["games"], steps=st["steps"], replay=len(replay), games_per_hour=round(gph),
                usd=round(spent_usd(), 3), policy_loss=round(lp, 4), value_loss=round(lv, 4),
                eval_s=round(t_eval, 1), train_s=round(t_train, 1), prep_s=round(t_prep, 1), gpu_s=round(t_gpu, 1),
                apply_s=round(t_apply, 1), rounds=rounds, views_last=m,
                vs_old_score=round(float(np.mean(win_scores)), 3) if win_scores else None,
            )
            win_scores = []
            last_log = now
            games_at_log = st["games"]
            t_eval = t_train = t_prep = t_gpu = t_apply = 0.0
            rounds = 0
        if now - last_save > cfg["save_every_s"]:
            save_state()
            last_save = now
        if st["games"] >= cfg["max_games"]:
            stop_reason = "max_games"
        elif spent_usd() >= cfg["budget_usd"]:
            stop_reason = "budget"
        elif (now - t_start) / 3600 >= cfg["max_hours"]:
            stop_reason = "max_hours"
        if stop_reason:
            break
    save_state()
    log(root, "stopped", reason=stop_reason, games=st["games"], usd=round(spent_usd(), 3))
    return dict(reason=stop_reason, games=st["games"], usd=spent_usd())
