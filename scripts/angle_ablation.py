#!/usr/bin/env python3
"""Measure how well a checkpoint predicts grasp *orientation*.

Validation AP mostly measures *where* to grasp, and stays high even when the
angle head has collapsed, which is exactly what happened without rotation
augmentation. This script isolates orientation with two numbers per model:

``angle_error_deg``
    Mean absolute difference between the predicted grasp angle and the oracle's,
    over elongated objects only (a cylinder or sphere has no meaningful angle).
    Wrapped to a half turn, so **random guessing scores 45 degrees**.

``bin_spread``
    Range of predicted quality across the twelve angle bins *at the pixel the
    model chose*. A collapsed angle head gives ~0: it predicts the same success
    probability whichever way the gripper is turned.

    python scripts/angle_ablation.py --checkpoints runs/grasp_cnn_norot/best.pt runs/grasp_cnn/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401


def measure(checkpoint: str, episodes: int, offset: int) -> dict:
    """The measurement lives in ``simgrasp.angle_metric``, shared with the scaling study."""
    from simgrasp.angle_metric import measure_angle_error

    return measure_angle_error(checkpoint, episodes=episodes, offset=offset, device="cpu")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+",
                    default=["runs/grasp_cnn_norot/best.pt", "runs/grasp_cnn/best.pt"],
                    help="no-rotation checkpoint first, rotation second")
    ap.add_argument("--episodes", type=int, default=10, help="episodes per category")
    ap.add_argument("--offset", type=int, default=2_000_000)
    ap.add_argument("--out", default="results/angle_ablation.json")
    args = ap.parse_args()

    results = []
    for ck in args.checkpoints:
        if not Path(ck).exists():
            print(f"skipping missing checkpoint {ck}")
            continue
        print(f"measuring {ck} ...", flush=True)
        results.append(measure(ck, args.episodes, args.offset))

    print()
    print(f"{'checkpoint':<32}{'all':>10}{'seen':>10}{'held-out':>11}{'n':>6}")
    print("-" * 69)
    for r in results:
        print(f"{r['checkpoint']:<32}{r['angle_error_deg']:>7.1f} deg"
              f"{r['angle_error_deg_seen']:>7.1f} deg{r['angle_error_deg_heldout']:>8.1f} deg"
              f"{r['n_scored']:>6}")
    print("-" * 69)
    print("mean |grasp angle - oracle angle|, degrees; random guessing scores 45")
    if results:
        print(f"scored only shapes with a determinate grasp axis "
              f"({results[0]['n_skipped_indeterminate']} symmetric/near-square episodes skipped)")

    payload: dict = {"runs": results}
    if len(results) == 2:
        # Keys the report generator consumes.
        payload.update({
            "norot_deg": results[0]["angle_error_deg"],
            "rot_deg": results[1]["angle_error_deg"],
            "norot_spread": results[0]["bin_spread"],
            "rot_spread": results[1]["bin_spread"],
        })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
