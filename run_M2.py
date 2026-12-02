"""tm2d speed benchmark on the MacBook Air (Apple M2; vkdispatch through MoltenVK). Writes results_M2/.

    python run_M2.py [--device 0] [options]          (python run_M2.py --help for the options)

Run it with the tm2d environment's Python. Plug the laptop in, close other applications and keep it on a hard
surface: the monitor flags battery power and other busy processes, but GPU use by other processes cannot be seen
without root. Takes about 3 hours.

The benchmark: RNA polymerase I (4c3h, C1; 316,416 rotations at 3.5 deg) in 256^2 images with a 256 px template box;
atomic and density templates; the full map or a central 16 x 16 window (output radius 8); 1 or 8 images; 1 or 8
defoci: 16 configurations. Each runs in a fresh process: timed start-up, 30 s warm-up, 3 timed trials (median
reported), timed collection of the results, then a check that every simulated particle was found.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
import benchlib as bl  # noqa: E402

SIZES = (256,)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0, help="vkdispatch device index (default 0)")
    bl.common_args(ap, trials_4096=0)
    a = ap.parse_args()
    groups, defaults, workers = bl.setup(a, SIZES)
    bl.run_suite("M2", groups, monitor=bl.MacMonitor(None), workers=workers, defaults=defaults,
                 tm2d_tree=a.tm2d_tree, vk_device=a.device, results_dir=a.results_dir,
                 full_protocol=bl.full_protocol(ap, a), dry_run=a.dry_run)


if __name__ == "__main__":
    main()
