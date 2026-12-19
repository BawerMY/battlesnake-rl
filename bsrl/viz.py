"""Live network visualisation support for the snake server (page: /viz).

- VizNet: the same ONNX network, with its hidden layers exposed as extra outputs.
- Frames: the latest picture of "what the snake saw and thought" per source (arena game or demo).
- Demo: a self-play game run locally so there is always something to watch.
"""

import base64
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import onnxruntime as ort

PLANE_NAMES = [
    "off board", "my body (countdown)", "my tail moves", "enemy bodies (countdown)",
    "enemy tails move", "enemy heads >= me", "enemy heads < me",
    "reach of >= heads", "reach of < heads", "food", "fatal next turn",
]
GLOBAL_NAMES = ["my health", "lowest enemy health", "length lead", "my length", "enemies alive"]
VALUE_NAMES = ["me", "enemy 1 (longest)", "enemy 2", "enemy 3"]


def _layer_specs(graph):
    """(key, label, tensor name, signed) for each hidden layer we show, in forward order."""
    names = {o for n in graph.node for o in n.output}
    specs = [("stem", "Stem conv 5x5 + globals", "/Add_output_0", True)]
    i = 0
    while any(n.startswith(f"/blocks.{i}/") for n in names):
        adds = [n.output[0] for n in graph.node if n.op_type == "Add" and n.name.startswith(f"/blocks.{i}/")]
        gpool = any(n.name.startswith(f"/blocks.{i}/gpool") for n in graph.node)
        specs.append((f"block{i}", f"Residual block {i + 1}" + (" (global pooling)" if gpool else ""), adds[-1], True))
        i += 1
    specs += [
        ("trunk", "Trunk out (BN + ReLU)", "/Relu_output_0", False),
        ("phid", "Policy head 1x1 conv", "/Relu_1_output_0", False),
        ("pmap", "Policy map", "/p2/Conv_output_0", True),
        ("vhid", "Value head 1x1 conv", "/Relu_2_output_0", False),
    ]
    return [s for s in specs if s[2] in names]


class VizNet:
    def __init__(self, path):
        m = onnx.load(path)
        self.specs = _layer_specs(m.graph)
        have = {o.name for o in m.graph.output}
        for _, _, t, _ in self.specs:
            if t not in have:
                m.graph.output.append(onnx.helper.make_empty_tensor_value_info(t))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
        self.out_names = ["logits", "values"] + [t for _, _, t, _ in self.specs]

    def run(self, planes_u8, glob):
        planes = planes_u8.astype(np.float32) * (1.0 / 64)
        outs = self.sess.run(self.out_names, {"planes": planes, "globals": glob.astype(np.float32)})
        return outs[0][0], outs[1][0], outs[2:]


def _q(x):
    """[C,H,W] float -> (base64 uint8 with 128 = 0, per-channel scales)."""
    c = x.shape[0]
    flat = x.reshape(c, -1)
    scale = np.maximum(np.abs(flat).max(axis=1), 1e-6)
    q = np.clip(np.round(flat / scale[:, None] * 127) + 128, 1, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode(), [float(s) for s in scale]


def _clean(d):
    """NaN (unvisited move) -> None so the frame is valid JSON."""
    return {k: ([None if isinstance(x, float) and x != x else x for x in v] if isinstance(v, list) else v) for k, v in d.items()}


def build_frame(viz, an, request, name, think_s):
    me = an.me
    planes, glob = an.encode_root(me)
    logits, values, hidden = viz.run(planes, glob)
    p = np.exp(logits - logits.max())
    layers = []
    inp = planes[0].astype(np.float32) / 64
    d, s = _q(inp)
    layers.append({"key": "input", "label": "Input planes (head-centred, heading up)", "c": inp.shape[0],
                   "signed": False, "data": d, "scale": s, "names": PLANE_NAMES})
    for (key, label, _, signed), h in zip(viz.specs, hidden):
        h = h[0]
        d, s = _q(h)
        layers.append({"key": key, "label": label, "c": h.shape[0], "signed": signed, "data": d, "scale": s})
    board = request["board"]
    return {
        "snake": name,
        "game": request.get("game", {}).get("id", ""),
        "turn": request.get("turn", 0),
        "you": request["you"]["id"],
        "board": {"w": board["width"], "h": board["height"], "food": board.get("food", []),
                  "snakes": [{"id": x["id"], "name": x.get("name", ""), "health": x["health"], "body": x["body"]}
                             for x in board["snakes"]]},
        "me": me,
        "sims": an.sims,
        "think_ms": round(think_s * 1000),
        "globals": [float(v) for v in glob[0]],
        "global_names": GLOBAL_NAMES,
        "net_logits": [float(v) for v in logits],
        "net_prior": [float(v) for v in p / p.sum()],
        "net_values": [float(v) for v in values],
        "value_names": VALUE_NAMES,
        "stats": [_clean(d) for d in an.root_stats()],
        "layers": layers,
    }


class Frames:
    """Latest frame per source + a global sequence number for cheap polling."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frames = {}  # source -> (seq, t, frame)
        self.seq = 0
        self.last_poll = 0.0

    def watching(self):
        return time.time() - self.last_poll < 30

    def put(self, source, frame):
        with self.lock:
            self.seq += 1
            self.frames[source] = (self.seq, time.time(), frame)
            # forget sources idle for 10 minutes
            old = [k for k, v in self.frames.items() if time.time() - v[1] > 600]
            for k in old:
                del self.frames[k]

    def get(self, source, since):
        self.last_poll = time.time()
        with self.lock:
            srcs = sorted(((k, v[0], v[1]) for k, v in self.frames.items()), key=lambda x: -x[2])
            sources = [{"key": k, "age": round(time.time() - t, 1)} for k, _, t in srcs]
            if source in ("", "auto") and srcs:
                source = srcs[0][0]
            hit = self.frames.get(source)
            out = {"seq": self.seq, "source": source, "sources": sources}
            if hit and hit[0] > since:
                out["frame_seq"] = hit[0]
                out["frame"] = hit[2]
            elif hit:
                out["frame_seq"] = hit[0]
            return out


class Demo:
    """A 4-player self-play game on the server, one snake per seat, for watching."""

    START = [(1, 1), (1, 9), (9, 1), (9, 9), (1, 5), (5, 1), (5, 9), (9, 5)]
    COLORS = ["#3FB97A", "#E0533D", "#3D7BE0", "#E0B33D"]

    def __init__(self, think, frames):
        self.think = think  # think(name, body_bytes, source, budget_ms) -> move
        self.frames = frames
        self.thread = None
        self.stop_flag = threading.Event()
        self.cfg = {"seats": ["gen0"] * 4, "delay": 0.5}
        self.status = {"running": False}
        self.pool = ThreadPoolExecutor(4)

    def start(self, seats, delay):
        self.stop()
        self.cfg = {"seats": seats, "delay": delay}
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self._loop, args=(self.stop_flag,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.thread = None
        self.status = {"running": False}

    def _new_game(self, rng):
        corners = rng.sample(self.START[:4], 4) if rng.random() < 0.5 else rng.sample(self.START[4:], 4)
        snakes = []
        for i, (x, y) in enumerate(corners):
            snakes.append({"id": f"s{i}", "name": f"{self.cfg['seats'][i]} #{i + 1}", "health": 100,
                           "body": [{"x": x, "y": y}] * 3, "seat": self.cfg["seats"][i]})
        food = [{"x": 5, "y": 5}]
        for x, y in corners:
            fx, fy = x + (1 if x < 5 else -1 if x > 5 else 0), y + (1 if y < 5 else -1 if y > 5 else 0)
            if (fx, fy) != (x, y) and (fx, fy) != (5, 5):
                food.append({"x": fx, "y": fy})
        return snakes, food

    def _loop(self, stop):
        import bscore

        rng = random.Random()
        gid = 0
        while not stop.is_set():
            gid += 1
            snakes, food = self._new_game(rng)
            turn = 0
            game_id = f"demo-{gid}"
            while not stop.is_set():
                if not self.frames.watching():  # nobody looking: pause
                    self.status = {"running": True, "paused": True, "game": game_id, "turn": turn}
                    time.sleep(0.5)
                    continue
                t0 = time.time()
                board = {"width": 11, "height": 11, "food": food, "hazards": [],
                         "snakes": [{k: v for k, v in s.items() if k != "seat"} | {"head": s["body"][0], "length": len(s["body"])}
                                    for s in snakes]}
                def one(k):
                    s = snakes[k]
                    req = {"game": {"id": game_id, "ruleset": {"name": "standard", "version": "v1"}, "timeout": 500},
                           "turn": turn, "board": board, "you": board["snakes"][k]}
                    # no arena timeout here: think as long as the chosen pace allows (200-1000 ms)
                    budget_ms = min(1000, max(200, self.cfg["delay"] * 1000 - 50))
                    return self.think(s["seat"], json.dumps(req).encode(), f"demo: {s['name']}", budget_ms)

                moves = list(self.pool.map(one, range(len(snakes))))  # all seats think in parallel
                res = json.loads(bscore.simulate(json.dumps({"game": {}, "turn": turn, "board": board, "you": board["snakes"][0]}), moves))
                nxt = []
                for s, r in zip(snakes, res["snakes"]):
                    if r["alive"]:
                        nxt.append(s | {"health": r["health"], "body": [{"x": x, "y": y} for x, y in r["body"]]})
                snakes = nxt
                food = [{"x": x, "y": y} for x, y in res["food"]]
                # standard food spawning: min 1, else 15% chance
                if len(food) < 1 or rng.random() < 0.15:
                    used = {(p["x"], p["y"]) for s in snakes for p in s["body"]} | {(p["x"], p["y"]) for p in food}
                    free = [(x, y) for x in range(11) for y in range(11) if (x, y) not in used]
                    if free:
                        x, y = rng.choice(free)
                        food.append({"x": x, "y": y})
                turn += 1
                self.status = {"running": True, "paused": False, "game": game_id, "turn": turn, "alive": len(snakes)}
                if len(snakes) <= 1:
                    break
                time.sleep(max(0.0, self.cfg["delay"] - (time.time() - t0)))
            stop.wait(2.0)
