#!/usr/bin/env python3
"""Do the grasps that count as a success still hold a second later?

    python scripts/hold_check.py --workers 4

A trial scores as a success when the object is at least 8 cm up 0.4 s after the
lift. This replays the saved held-out grasps of the network and the depth rule
(results/baseline/*_trials.csv, so no training is needed), scores them again,
then waits and scores them once more. Writes one row per grasp to
results/hold_check.csv.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _bootstrap

FIELDS = ["policy", "episode", "category", "saved_success", "replay_success",
          "held", "lift_height", "height_after_hold"]
LIFTED = 0.08


def replay(job: tuple[str, list[dict], float]) -> list[dict]:
    from simgrasp.env import PandaGraspEnv
    from simgrasp.grasp import Grasp

    policy, rows, hold = job
    out = []
    with PandaGraspEnv(image_size=64, base_seed=0) as env:
        for r in rows:
            env.reset(int(r["episode"]), split="all")
            grasp = Grasp(*(float(r[f"grasp_{k}"]) for k in ("x", "y", "z", "yaw", "width")))
            res = env.execute(grasp)
            env.controller.settle(hold)
            pos, _ = env.randomizer.object_pose(env.data)
            height = float(pos[2]) - env.state.object_z0
            out.append(dict(zip(FIELDS, [
                policy, int(r["episode"]), r["category"], int(r["success"] == "True"),
                int(res.success), int(height >= LIFTED),
                round(res.lift_height, 3), round(height, 3)], strict=True)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", type=float, default=1.0, help="extra seconds to wait")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/hold_check.csv")
    args = ap.parse_args()

    jobs = []
    for policy in ("cnn", "heuristic"):
        with open(_bootstrap.ROOT / f"results/baseline/{policy}_trials.csv") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "unseen"]
        jobs += [(policy, rows[i::args.workers], args.hold) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        done = [r for part in pool.map(replay, jobs) for r in part]
    done.sort(key=lambda r: (r["policy"], r["episode"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(done)
    for policy in ("cnn", "heuristic"):
        rows = [r for r in done if r["policy"] == policy]
        print(f"{policy:10s} n={len(rows)}  saved {sum(r['saved_success'] for r in rows)}  "
              f"replayed {sum(r['replay_success'] for r in rows)}  "
              f"still up {args.hold:g} s later {sum(r['held'] for r in rows)}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
