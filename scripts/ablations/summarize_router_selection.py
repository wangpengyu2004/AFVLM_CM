"""Export per-seed and cross-seed results for one experiment ID."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from afl_vlm.experiments.router_ablation import safe_name  # noqa: E402
from afl_vlm.experiments.router_ablation_summary import write_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True, type=safe_name)
    args = parser.parse_args()
    print(write_summary(ROOT / "runs" / "ablations" / "router_selection" / args.experiment_id))


if __name__ == "__main__":
    main()
