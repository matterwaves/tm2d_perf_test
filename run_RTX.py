"""tm2d speed benchmark on the Linux workstation (NVIDIA RTX 6000 Ada). Writes results_RTX/.

    python run_RTX.py [--gpu 0] [options]            (python run_RTX.py --help for the options)

Run it with the tm2d environment's Python. It refuses to start if another process is using the chosen GPU; the
monitor also flags any process that appears on it during the timed trials. Takes about 8.5 hours, nearly all of it in
the 4096^2 searches.

The benchmark: RNA polymerase I (4c3h, C1; 316,416 rotations at 3.5 deg); atomic and density templates:
  - 256^2 images, 256 px template box, the full map or a central 16 x 16 window (output radius 8); 1 or 8 images x
    1 or 8 defoci: 16 configurations, 30 s warm-up, 3 timed trials (median reported);
  - 4096^2 images, 512 px template box, full map; 1 or 8 images x 1 or 8 defoci (the searches with a batch of 8 run
    with template_batch_size 7: 8 does not fit 8 images under the 4 GiB buffer limit, and 7 lets 8 defoci run in one
    pass; see benchlib.BATCH and K_OVERRIDE): 8 configurations, 120 s warm-up, 1 timed trial.
Each configuration runs in a fresh process: timed start-up, warm-up, timed trials, timed collection of the results,
then a check that every simulated particle was found.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests"))
import benchlib as bl  # noqa: E402

SIZES = (256, 4096)


def vk_device_for_gpu(python, tree, gpu_uuid):
    """vkdispatch device index of the nvidia-smi GPU with this UUID (the two orders can differ)."""
    probe = bl.run_json([python, "-I", os.path.join(bl.TESTS, "worker_tm2d.py"), "--probe"] + ([tree] if tree else []))
    want = gpu_uuid.replace("GPU-", "").replace("-", "").lower()
    for d in probe["vk_devices"]:
        if d["uuid"] and d["uuid"].lower() == want:
            return d["index"]
    raise RuntimeError(f"no Vulkan device with UUID {gpu_uuid}: {probe['vk_devices']}")


def gpu_users(gpu_uuid):
    """Compute processes currently on the GPU, as 'pid name' strings."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    users = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0] == gpu_uuid:
            users.append(f"{p[1]} {p[2]}")
    return users


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0, help="nvidia-smi GPU index (default 0)")
    ap.add_argument("--allow-busy-gpu", action="store_true", help="start even if another process is on the GPU")
    bl.common_args(ap, trials_4096=1, warmup_4096=120.0)
    a = ap.parse_args()
    groups, defaults, workers = bl.setup(a, SIZES)
    if a.dry_run:
        bl.run_suite("RTX", groups, monitor=None, workers=workers, defaults=defaults, tm2d_tree=a.tm2d_tree,
                     vk_device=None, dry_run=True)
        return
    monitor = bl.NvidiaMonitor(None, a.gpu)
    gpu_meta = monitor.meta()
    busy = gpu_users(monitor.gpu_uuid)
    if busy and not a.allow_busy_gpu:
        sys.exit(f"GPU {a.gpu} is in use by: {', '.join(busy)}. Wait for it to finish (or pass --allow-busy-gpu).")
    vk = vk_device_for_gpu(sys.executable, a.tm2d_tree, monitor.gpu_uuid)
    print(f"nvidia-smi GPU {a.gpu} ({monitor.gpu_uuid}) = vkdispatch device {vk}")
    bl.run_suite("RTX", groups, monitor=monitor, workers=workers, defaults=defaults, tm2d_tree=a.tm2d_tree,
                 vk_device=vk, results_dir=a.results_dir, full_protocol=bl.full_protocol(ap, a),
                 extra_meta={"gpu": gpu_meta})


if __name__ == "__main__":
    main()
