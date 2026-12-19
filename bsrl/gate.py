"""Pull new checkpoints from the Modal volume, test each against the current best, promote winners.

    uv run python -m bsrl.gate --run run1            # loop forever
    uv run python -m bsrl.gate --run run1 --once
"""

import argparse
import json
import os
import shutil
import subprocess
import time

from bsrl.match import play
from bsrl.onnxnet import OnnxNet

VOLUME = "bsrl"


def pull(run, local):
    os.makedirs(local, exist_ok=True)
    try:
        out = subprocess.run(["modal", "volume", "ls", VOLUME, f"{run}/checkpoints", "--json"], capture_output=True, text=True, check=True).stdout
        entries = json.loads(out)
    except Exception as e:  # noqa: BLE001
        print("pull failed:", e, flush=True)
        return
    for e in entries:
        name = os.path.basename(e.get("Filename") or e.get("filename") or e.get("path", ""))
        if not name.endswith((".onnx", ".json")):
            continue
        dst = os.path.join(local, name)
        if os.path.exists(dst):
            continue
        subprocess.run(["modal", "volume", "get", VOLUME, f"{run}/checkpoints/{name}", dst], capture_output=True)


def gate(local_dir, state_path, n_best=400, n_script=200):
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"best": None, "tested": {}}
    names = sorted(f[:-5] for f in os.listdir(local_dir) if f.endswith(".onnx") and f.startswith("ckpt_"))
    for name in names:
        if name in state["tested"]:
            continue
        path = os.path.join(local_dir, name + ".onnx")
        if not os.path.exists(os.path.join(local_dir, name + ".json")):
            continue
        net = OnnxNet(path, threads=8)
        res = {"vs_scripted": play(net, None, [0, 100, 101, 102], n_script)}
        if state["best"] is None:
            res["promoted"] = True
        else:
            best = OnnxNet(os.path.join(local_dir, state["best"] + ".onnx"), threads=8)
            res["vs_best"] = play(net, best, [0, 1, 1, 1], n_best)
            res["best_before"] = state["best"]
            res["promoted"] = res["vs_best"]["mean_score"] >= 0.10
        res["meta"] = json.load(open(os.path.join(local_dir, name + ".json")))
        res["tested_at"] = time.time()
        state["tested"][name] = res
        if res["promoted"]:
            state["best"] = name
            shutil.copyfile(path, os.path.join(os.path.dirname(state_path), "best.onnx.tmp"))
            os.replace(os.path.join(os.path.dirname(state_path), "best.onnx.tmp"), os.path.join(os.path.dirname(state_path), "best.onnx"))
        json.dump(state, open(state_path + ".tmp", "w"), indent=1)
        os.replace(state_path + ".tmp", state_path)
        print(json.dumps({"name": name, **{k: v for k, v in res.items() if k != "meta"}}), flush=True)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run1")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--no-pull", action="store_true")
    a = ap.parse_args()
    base = os.path.join("runs", a.run)
    local = os.path.join(base, "checkpoints")
    while True:
        if not a.no_pull:
            pull(a.run, local)
        gate(local, os.path.join(base, "gate.json"))
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
