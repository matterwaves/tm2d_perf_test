"""tm2d speed benchmarks on an NVIDIA workstation.

    python tests/run_nvidia.py --suite paper       [--gpu 0] [--tm2d-tree PATH] [options]
    python tests/run_nvidia.py --suite apoferritin [--gpu 0] [--tm2d-tree PATH] [options]

Run it with the tm2d environment's Python (it also runs the workers and the simulations).

Suites:
  paper        The manuscript grid with the ribosome (4v6x, C1, 316,416 rotations at 3.5 deg): atomic and density
               templates; 256^2 images with a 256 box (output radius 0 or 8) and 4096^2 images with a 512 box; 1 or 8
               micrographs; 1 or 8 defoci (24 configurations). Full rotation grid; 3 trials at 256^2, 1 trial after a
               120 s warm-up at 4096^2 (the 8 x 8 search alone takes about 3 h on an RTX 6000 Ada).
  apoferritin  Apoferritin (6z6u, O symmetry, 14,008 rotations): 4096^2, 512 box, 1 or 8 micrographs, 1 or 8 defoci,
               atomic and density templates (8 configurations).

Every configuration: fresh process; timed start-up (imports, data, whitening, template, compiled plan); untimed
warm-up of short searches; timed (short, full) searches; timed collection of the results; then a check that every
simulated particle was found. The GPU, its processes and the CPU load are monitored throughout; records with another
process on the GPU are flagged. Output: results/<suite>_<host>_<date>/.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchlib as bl


def vk_device_for_gpu(python, tree, gpu_uuid):
    """vkdispatch device index of the nvidia-smi GPU with this UUID (the two orders can differ)."""
    probe = bl.run_json([python, "-I", os.path.join(bl.TESTS, "worker_tm2d.py"), "--probe"] + ([tree] if tree else []))
    want = gpu_uuid.replace("GPU-", "").replace("-", "").lower()
    for d in probe["vk_devices"]:
        if d["uuid"] and d["uuid"].lower() == want:
            return d["index"]
    raise RuntimeError(f"no Vulkan device with UUID {gpu_uuid}: {probe['vk_devices']}")


def common_args(ap, rot4096_default, warm4096_default):
    ap.add_argument("--tm2d-tree", default=None,
                    help="tm2d checkout to put first on sys.path (default: the environment's tm2d)")
    ap.add_argument("--trials-256", type=int, default=3, help="timed trials per 256^2 configuration (default 3)")
    ap.add_argument("--trials-4096", type=int, default=1, help="timed trials per 4096^2 configuration (default 1)")
    ap.add_argument("--warmup-256", type=float, default=30.0, help="warm-up seconds at 256^2 (default 30)")
    ap.add_argument("--warmup-4096", type=float, default=warm4096_default,
                    help=f"warm-up seconds at 4096^2 (default {warm4096_default:g})")
    ap.add_argument("--n-small", type=int, default=512, help="rotations of the short search (<= 1/4 of the search)")
    ap.add_argument("--max-rot-256", type=int, default=0, help="rotations searched at 256^2 (0 = full grid)")
    ap.add_argument("--max-rot-4096", type=int, default=rot4096_default,
                    help=f"rotations searched at 4096^2, extrapolated to the full grid (0 = full grid; "
                         f"default {rot4096_default})")
    ap.add_argument("--K", type=int, default=None, help="tm2d template_batch_size (default: 8, halved if needed)")
    ap.add_argument("--only", default=None, help="run only configurations whose name contains this text")
    ap.add_argument("--dry-run", action="store_true", help="print the configurations and exit")


def suite_setup(a):
    groups = bl.paper_groups() if a.suite == "paper" else bl.apoferritin_groups()
    if a.only:
        groups = [[c for c in g if a.only in c["name"]] for g in groups]
        groups = [g for g in groups if g]
    defaults = {"trials": {256: a.trials_256, 4096: a.trials_4096}, "warmup_s": {256: a.warmup_256, 4096: a.warmup_4096},
                "max_rotations": {256: a.max_rot_256, 4096: a.max_rot_4096}, "n_small": a.n_small, "K": a.K}
    workers = {"tm2d": {"python": sys.executable, "script": os.path.join(bl.TESTS, "worker_tm2d.py"),
                        "probe": ["--probe"] + ([a.tm2d_tree] if a.tm2d_tree else [])}}
    return groups, defaults, workers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("paper", "apoferritin"), required=True)
    ap.add_argument("--gpu", type=int, default=0, help="nvidia-smi GPU index (default 0)")
    common_args(ap, rot4096_default=0, warm4096_default=120.0)
    a = ap.parse_args()
    groups, defaults, workers = suite_setup(a)
    monitor = bl.NvidiaMonitor(None, a.gpu)
    gpu_meta = monitor.meta()
    vk = vk_device_for_gpu(sys.executable, a.tm2d_tree, monitor.gpu_uuid)
    print(f"nvidia-smi GPU {a.gpu} ({monitor.gpu_uuid}) = vkdispatch device {vk}")
    bl.run_suite(a.suite, groups, monitor=monitor, workers=workers, defaults=defaults, tm2d_tree=a.tm2d_tree,
                 vk_device=vk, extra_meta={"gpu": gpu_meta}, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
