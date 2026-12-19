"""Battlesnake HTTP server: give it an ONNX network file, get a snake endpoint.

    uv run python -m bsrl.server --model runs/run1/best.onnx --ckpt-dir runs/run1/checkpoints --port 8765

URLs: /best (the current best, follows promotions), /gen0, /gen1, ... (fixed checkpoints,
one per 10k games). The bare root is pinned to gen0 (registered on the arena as "Gen0").
/viz is a live, pan-and-zoom view of the network thinking (arena games or a local demo game).

The model file is reloaded automatically when it changes on disk, so a new "best"
takes over from the next game without a restart.
"""

import argparse
import json
import os
import threading
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

import bscore
from bsrl.onnxnet import OnnxNet
from bsrl.viz import Demo, Frames, VizNet, build_frame

ARGS = None
_lock = threading.Lock()
_nets = {}  # path -> (mtime, OnnxNet)
_viz = {}  # path -> (mtime, VizNet)
FRAMES = Frames()
VIZ_HTML = os.path.join(os.path.dirname(__file__), "viz.html")

# One colour per generation so separate registrations are easy to tell apart on the board.
# Per-generation look on the arena; gens not listed fall back to COLORS.
STYLES = {
    "gen0": ("#F4A62A", "silly", "curled"),      # DummyOnPurpose: amber, goofy face
    "gen10": ("#2563EB", "shades", "bolt"),      # HopefullyNotDummy: royal blue, sunglasses
}
COLORS = ["#3FB97A", "#E0533D", "#3D7BE0", "#E0B33D", "#9B3DE0", "#3DD6E0", "#E03DA4", "#8BC34A", "#FF7F50", "#607D8B"]


def resolve(name):
    """Map a URL name to (onnx path, colour). 'best' -> best model; '' (root) and 'genN' -> checkpoint N*10k.

    The bare root is pinned to gen0 because it was registered on the arena as "Gen0"."""
    if name == "":
        name = "gen0"
    if name == "best":
        return ARGS.model, COLORS[0]
    if name.startswith("gen") and name[3:].isdigit() and ARGS.ckpt_dir:
        n = int(name[3:])
        path = os.path.join(ARGS.ckpt_dir, f"ckpt_{n * ARGS.ckpt_every:06d}.onnx")
        if os.path.exists(path):
            return path, COLORS[(n + 1) % len(COLORS)]
    return None, None


def get_net(path):
    mtime = os.path.getmtime(path)
    with _lock:
        hit = _nets.get(path)
        if hit is None or hit[0] != mtime:
            _nets[path] = (mtime, OnnxNet(path, threads=ARGS.threads))
            print(f"loaded {path}", flush=True)
        return _nets[path][1]


def get_viz(path):
    mtime = os.path.getmtime(path)
    with _lock:
        hit = _viz.get(path)
        if hit is None or hit[0] != mtime:
            _viz[path] = (mtime, VizNet(path))
        return _viz[path][1]


def snake_names():
    names = ["best"]
    if ARGS.ckpt_dir and os.path.isdir(ARGS.ckpt_dir):
        n = 0
        while os.path.exists(os.path.join(ARGS.ckpt_dir, f"ckpt_{n * ARGS.ckpt_every:06d}.onnx")):
            names.append(f"gen{n}")
            n += 1
    return names


app = FastAPI()
app.add_middleware(GZipMiddleware, minimum_size=2000)


# --- live visualisation (must be registered before the /{name} routes) ---
@app.get("/viz")
@app.get("/viz/")
def viz_page():
    return FileResponse(VIZ_HTML, headers={"Cache-Control": "no-cache"})


@app.get("/viz/frame")
def viz_frame(source: str = "auto", since: int = 0):
    out = FRAMES.get(source, since)
    out["demo"] = DEMO.status
    out["snakes"] = snake_names()
    return out


@app.post("/viz/demo")
async def viz_demo(req: Request):
    cfg = await req.json()
    if cfg.get("action") == "stop":
        await run_in_threadpool(DEMO.stop)
    else:
        names = snake_names()
        seats = [x if x in names else "gen0" for x in cfg.get("seats", ["gen0"] * 4)][:4]
        seats += ["gen0"] * (4 - len(seats))
        delay = min(5.0, max(0.0, float(cfg.get("delay", 0.5))))
        await run_in_threadpool(DEMO.start, seats, delay)
    return {"ok": True}


def info(name):
    path, color = resolve(name)
    if path is None:
        return JSONResponse({"error": f"unknown snake '{name}'"}, status_code=404)
    color, head, tail = STYLES.get(name or "gen0", (color, "smart-caterpillar", "round-bum"))
    return {"apiversion": "1", "author": "bsrl", "color": color, "head": head, "tail": tail,
            "version": name or "gen0"}


def think(name, body, source=None, budget_ms=None):
    t0 = time.time()
    path, _ = resolve(name)
    if path is None:
        return JSONResponse({"error": f"unknown snake '{name}'"}, status_code=404)
    data = json.loads(body)
    timeout_ms = data.get("game", {}).get("timeout", 500)
    budget = (budget_ms if budget_ms else min(ARGS.think_ms, timeout_ms - ARGS.margin_ms)) / 1000.0
    net = get_net(path)
    an = bscore.Analyzer(body.decode())
    while time.time() - t0 < budget:
        prep = an.prepare()
        if prep is None:
            break
        planes, glob = prep
        logits, values = net(planes, glob)
        an.apply(logits, values)
        if an.sims >= ARGS.max_sims:
            break
    mv = an.best_move(mixed=True, seed=int(t0 * 1000) & 0xFFFFFFFF)
    think_s = time.time() - t0
    if FRAMES.watching():
        try:
            if source is None:
                gid = data.get("game", {}).get("id", "")[:8]
                source = f"arena: {name or 'gen0'} · game {gid} · {data['you'].get('name', '')}"
            frame = build_frame(get_viz(path), an, data, name or "gen0", think_s)
            frame["move"] = mv
            FRAMES.put(source, frame)
        except Exception as e:  # never let the visualisation break a move
            print("viz error:", repr(e), flush=True)
    return mv, an.sims


def think_response(name, body):
    out = think(name, body)
    if isinstance(out, JSONResponse):
        return out
    mv, sims = out
    return JSONResponse({"move": mv, "shout": f"{name or 'gen0'}: {sims} sims"})


def demo_think(name, body, source, budget_ms):
    out = think(name, body, source, budget_ms)
    return "up" if isinstance(out, JSONResponse) else out[0]


DEMO = Demo(demo_think, FRAMES)


# Root paths serve gen0; /<name>/... serves a named snake (best, gen0, gen1, ...).
# Move handlers run in a thread pool so several of our snakes in one game think in parallel.
@app.get("/")
def info_root():
    return info("")


@app.get("/{name}")
@app.get("/{name}/")
def info_named(name: str):
    return info(name)


@app.post("/start")
@app.post("/end")
@app.post("/{name}/start")
@app.post("/{name}/end")
def start_end(name: str = ""):
    return {}


@app.post("/move")
async def move_root(req: Request):
    body = await req.body()
    return await run_in_threadpool(think_response, "", body)


@app.post("/{name}/move")
async def move_named(name: str, req: Request):
    body = await req.body()
    return await run_in_threadpool(think_response, name, body)


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--think-ms", type=int, default=350)
    ap.add_argument("--margin-ms", type=int, default=120)
    ap.add_argument("--max-sims", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ckpt-dir", default=None, help="serve /genN from <dir>/ckpt_{N*ckpt_every}.onnx")
    ap.add_argument("--ckpt-every", type=int, default=10000)
    ARGS = ap.parse_args()
    get_net(ARGS.model)
    uvicorn.run(app, host=ARGS.host, port=ARGS.port, log_level="warning")


if __name__ == "__main__":
    main()
