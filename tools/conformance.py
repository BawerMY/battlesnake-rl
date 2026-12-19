"""Check our rules engine against the official Battlesnake CLI.

Plays games with the official engine (our server for all 4 snakes), then replays every turn
through bscore.simulate and checks bodies, health, eliminations and eaten food match.
"""

import itertools
import json
import subprocess
import sys

import bscore

DIRS = ["up", "down", "left", "right"]


def infer_move(a, b):
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    return {(0, 1): "up", (0, -1): "down", (-1, 0): "left", (1, 0): "right"}.get((dx, dy))


def check_game(path):
    lines = [json.loads(l) for l in open(path)]
    states = [l for l in lines if "board" in l]
    bad = 0
    for s0, s1 in zip(states, states[1:]):
        snakes0 = s0["board"]["snakes"]
        alive1 = {s["id"]: s for s in s1["board"]["snakes"]}
        known = [infer_move(s["body"][0], alive1[s["id"]]["body"][0]) if s["id"] in alive1 else None for s in snakes0]
        unknown = [i for i, m in enumerate(known) if m is None]
        req = dict(s0)
        req["you"] = snakes0[0]
        ok = False
        for combo in itertools.product(DIRS, repeat=len(unknown)):
            mv = list(known)
            for i, d in zip(unknown, combo):
                mv[i] = d
            out = json.loads(bscore.simulate(json.dumps(req), mv))
            good = True
            for s, o in zip(snakes0, out["snakes"]):
                if s["id"] in alive1:
                    t = alive1[s["id"]]
                    if not o["alive"] or o["health"] != t["health"] or o["body"] != [[p["x"], p["y"]] for p in t["body"]]:
                        good = False
                        break
                elif o["alive"]:
                    good = False
                    break
            if good:
                ours = {tuple(f) for f in out["food"]}
                theirs = {(f["x"], f["y"]) for f in s1["board"]["food"]}
                if not ours <= theirs:
                    good = False
                elif len(theirs - ours) > 1 and len(ours) >= 1:
                    good = False
            if good:
                ok = True
                break
        if not ok:
            bad += 1
            print("MISMATCH at turn", s0["turn"], file=sys.stderr)
    return len(states) - 1, bad


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    url = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8011"
    tot = bad = 0
    for g in range(n):
        out = f"/tmp/claude-1000/conf_{g}.jsonl"
        args = ["tools/bscli/battlesnake", "play", "-W", "11", "-H", "11", "-g", "standard", "-o", out]
        for name in "abcd":
            args += ["--name", name, "--url", url]
        subprocess.run(args, capture_output=True, timeout=600)
        t, b = check_game(out)
        tot += t
        bad += b
        print(f"game {g}: {t} turns, {b} mismatches", flush=True)
    print(f"TOTAL {tot} turns checked, {bad} mismatches")
