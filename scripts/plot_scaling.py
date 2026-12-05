#!/usr/bin/env python3
"""Redraw the scaling curve from a finished run.

    python scripts/plot_scaling.py --result results/scaling/mujoco/scaling.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    import json

    from simgrasp.scaling_plot import plot_scaling

    result = json.loads(Path(args.result).read_text())
    out = Path(args.out) if args.out else Path(args.result).with_name("scaling_curve.png")
    print(f"wrote {plot_scaling(result, out, title=args.title)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
