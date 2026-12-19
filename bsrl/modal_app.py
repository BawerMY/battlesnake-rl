"""Modal app: GPU self-play + training.

    modal run bsrl/modal_app.py --mode bench --gpu L4          # ~7 min throughput test
    modal run --detach bsrl/modal_app.py --mode train --run run1 --max-games 50000
"""

import modal

app = modal.App("bsrl")
vol = modal.Volume.from_name("bsrl", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "build-essential", "pkg-config")
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .pip_install("torch==2.15.0", "numpy", "maturin>=1.7", "onnx", "onnxscript")
    .add_local_dir("crates/bscore", "/src/bscore", copy=True, ignore=["target", "**/target/**"])
    .run_commands(
        "cd /src/bscore && PATH=/root/.cargo/bin:$PATH maturin build --release -o /wheels && pip install /wheels/*.whl"
    )
    .add_local_python_source("bsrl")
)

# $/hour: GPU + 8 physical cores + 16 GiB, from Modal's per-second prices.
RATES = {"T4": 0.59 + 0.377 + 0.128, "L4": 0.80 + 0.377 + 0.128, "A10": 1.10 + 0.377 + 0.128}


@app.function(image=image, gpu="L4", cpu=8.0, memory=16384, volumes={"/vol": vol}, timeout=24 * 3600,
              retries=modal.Retries(max_retries=5, initial_delay=10.0))
def train(run: str, overrides: dict):
    from bsrl.train import run as run_training

    return run_training(f"/vol/{run}", device="cuda", commit=vol.commit, **overrides)


@app.local_entrypoint()
def main(mode: str = "bench", run: str = "run1", gpu: str = "L4", max_games: int = 50000, budget: float = 30.0,
         n_slots: int = 768):
    rate = RATES[gpu]
    if mode == "bench":
        ov = dict(max_hours=0.07, imit_games=300, imit_steps=100, ckpt_every=10**9, usd_per_hour=rate,
                  budget_usd=1.0, n_slots=n_slots, min_replay=5000)
        res = train.with_options(gpu=gpu).remote(f"bench_{gpu}_{n_slots}", ov)
    else:
        ov = dict(max_games=max_games, budget_usd=budget, usd_per_hour=rate, n_slots=n_slots)
        res = train.with_options(gpu=gpu).remote(run, ov)
    print(res)


@app.function(image=image, gpu="L4", cpu=8.0, memory=16384, timeout=900)
def bench_net(batch: int = 6144):
    import time

    import torch

    from bsrl.model import Net

    out = {}
    x = torch.rand(batch, 11, 21, 21, device="cuda")
    g = torch.rand(batch, 5, device="cuda")

    def timeit(fn, n=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return batch * n / (time.time() - t)

    torch.backends.cudnn.benchmark = True
    m = Net().cuda().eval()
    with torch.no_grad():
        out["fp32"] = timeit(lambda: m(x, g))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out["bf16"] = timeit(lambda: m(x, g))
        mh = Net().cuda().eval().half()
        out["fp16_weights"] = timeit(lambda: mh(x.half(), g.half()))
        mc = Net().cuda().eval().to(memory_format=torch.channels_last)
        xc = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out["bf16_cl"] = timeit(lambda: mc(xc, g))
        mhc = Net().cuda().eval().half().to(memory_format=torch.channels_last)
        xhc = x.half().to(memory_format=torch.channels_last)
        out["fp16_cl"] = timeit(lambda: mhc(xhc, g.half()))
        try:
            comp = torch.compile(mhc, mode="max-autotune-no-cudagraphs")
            out["fp16_cl_compiled"] = timeit(lambda: comp(xhc, g.half()))
        except Exception as e:  # noqa: BLE001
            out["compile_error"] = str(e)[:300]
    print(out)
    return out


@app.function(image=image, gpu="L4", cpu=8.0, memory=16384, timeout=900)
def profile_round(n_slots: int = 1536, compile: bool = True, mode: str = "max-autotune-no-cudagraphs"):
    import time

    import numpy as np
    import torch

    import bscore
    from bsrl.model import Infer, Net

    torch.backends.cudnn.benchmark = True
    model = Net().cuda().eval()
    inf = Infer(model, "cuda", compile=compile, mode=mode)
    t0 = time.time()
    inf(np.zeros((6000, 11, 21, 21), np.uint8), np.zeros((6000, 5), np.float32))
    compile_s = time.time() - t0
    pool = bscore.Pool(n_slots, 1, sims_full=64, sims_fast=16)
    t = dict(prep=0.0, infer=0.0, apply=0.0)
    for r in range(60):
        if r == 10:
            t = dict(prep=0.0, infer=0.0, apply=0.0)
            torch.cuda.synchronize()
        a = time.time()
        planes, glob, nets = pool.prepare()
        b = time.time()
        l, v = inf(planes, glob)
        c = time.time()
        pool.apply(l, v)
        d = time.time()
        t["prep"] += b - a
        t["infer"] += c - b
        t["apply"] += d - c
    out = {k: round(x / 50 * 1000, 1) for k, x in t.items()}
    out["views"] = len(nets)
    out["compile_s"] = round(compile_s, 1)
    # pieces of infer
    m = len(planes)
    a = time.time()
    p = torch.from_numpy(planes).cuda().float()
    torch.cuda.synchronize()
    out["upload_ms"] = round((time.time() - a) * 1000, 1)
    print(out)
    return out
