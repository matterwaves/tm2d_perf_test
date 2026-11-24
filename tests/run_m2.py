"""tm2d speed benchmarks on an Apple silicon laptop (M2; vkdispatch through MoltenVK).

    python tests/run_m2.py --suite paper       [--tm2d-tree PATH] [options]
    python tests/run_m2.py --suite apoferritin [options]

Run it with the tm2d environment's Python. Plug the laptop in, close other applications, and keep it on a hard
surface: the monitor flags battery power and other busy processes, but GPU use by other processes cannot be seen
without root.

Suites and protocol as run_nvidia.py, with one difference: by default the 4096^2 searches run the first 4096
rotations and extrapolate to the full grid (--max-rot-4096 0 for full searches). Configurations that need more memory
than the GPU allows are retried with smaller template batches (recorded in the JSON as K_fallbacks).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchlib as bl
from run_nvidia import common_args, suite_setup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("paper", "apoferritin"), required=True)
    ap.add_argument("--device", type=int, default=0, help="vkdispatch device index (default 0)")
    common_args(ap, rot4096_default=4096, warm4096_default=120.0)
    a = ap.parse_args()
    groups, defaults, workers = suite_setup(a)
    bl.run_suite(a.suite, groups, monitor=bl.MacMonitor(None), workers=workers, defaults=defaults,
                 tm2d_tree=a.tm2d_tree, vk_device=a.device, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
