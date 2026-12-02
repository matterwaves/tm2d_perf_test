"""Shared worker code (numpy + standard library only).

A worker runs ONE benchmark configuration in a fresh process (started by run_M2.py / run_RTX.py through
benchlib.py) and writes one JSON file. Protocol:

  1. start-up, timed separately: imports, reading the micrographs, whitening weights, the template, building and
     compiling the search;
  2. warm-up, untimed: repeated short searches (the first n_small rotations) for warmup_s seconds, so that first-use
     costs are paid and the GPU is at its loaded clock and temperature;
  3. `trials` timed repeats of (short search: n cross-correlations, time t; full search: N cross-correlations,
     time T). The matching rate is N / T. r = (N - n) / (T - t) is the steady-state rate without the fixed cost of a
     search call. With a rotation subset, the full search time is estimated as T + (N_full - N) / r;
  4. finish, timed: collecting the results of the last full search (z-score and MIP maps to the host);
  5. check, untimed: every simulated particle must be found (score >= threshold within `radius` px of its true
     center). The score is the z-score after a full-grid search. After a rotation subset it is the SNR (MIP): the
     first rotations of the grid are close together, so many of them correlate with the particle and the per-pixel
     mean and std over the subset are inflated, which lowers z far below its full-grid value.

Total time = start-up + full search + finish: the time a script running this one search would take, without the
warm-up.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, DATA)
import simlib  # noqa: E402  (constants only; its tm2d imports are lazy)

Z_THRESHOLD = 7.0       # detection threshold: z-score after a full-grid search, SNR (MIP) after a rotation subset
DETECT_RADIUS = 3       # px around the true center


def load_config():
    with open(sys.argv[1]) as f:
        return json.load(f)


def git_info(path):
    """Commit, branch and number of modified tracked files of the git checkout holding `path`, or None."""
    d = path if os.path.isdir(path) else os.path.dirname(path)
    try:
        head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()
        branch = subprocess.run(["git", "-C", d, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
        return {"commit": head, "branch": branch, "modified_files": len(dirty.splitlines()) if dirty else 0}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_micrographs(cfg):
    import mrcfile
    stem = os.path.join(DATA, f"sim_{cfg['size']}_{cfg['molecule']}")
    with mrcfile.open(stem + ".mrc", permissive=True) as m:
        mics = np.asarray(m.data[:cfg["mics"]], dtype=np.float32)
    with open(stem + ".json") as f:
        truth = json.load(f)
    if mics.shape[0] < cfg["mics"]:
        raise ValueError(f"{stem}.mrc holds {mics.shape[0]} images, {cfg['mics']} needed: re-run the sim script with --count")
    return mics, truth


def rotations(cfg):
    """(full grid, rotations searched, rotations of the short search)."""
    full = np.load(os.path.join(DATA, f"rotations_{cfg['symmetry']}.npy"))
    run = full[:cfg["max_rotations"]] if cfg.get("max_rotations") else full
    return full, run, run[:min(cfg["n_small"], len(run) // 4)]


def simulation_record(truth):
    """The simulation's settings, seed, software and file checksums (everything but the particle list)."""
    return {k: v for k, v in truth.items() if k != "particles"}


def defoci(cfg):
    return simlib.DEFOCUS_0 + simlib.DEFOCUS_STEP * np.arange(cfg["defoci"])


def check_detection(z_maps, truth, mics, to_map_index, snr_maps=None, metric="z"):
    """z_maps (M, h, w); to_map_index(row, col) -> (i, j) map index of a particle centered at micrograph pixel (row, col).
    snr_maps: MIP (SNR) maps, recorded too; metric "z" or "snr": the score compared with Z_THRESHOLD."""
    per_image, n_found, n_total, z_at_truth, snr_at_truth = [], 0, 0, [], []
    peak = lambda a: float(np.nanmax(a)) if a.size and np.isfinite(a).any() else float("nan")
    for m in range(mics):
        found = 0
        for p in truth["particles"][m]:
            i, j = to_map_index(*p["center_rc"])
            r = DETECT_RADIUS
            win = (slice(max(i - r, 0), i + r + 1), slice(max(j - r, 0), j + r + 1))
            z = peak(z_maps[m][win])
            z_at_truth.append(z)
            if snr_maps is not None:
                snr_at_truth.append(peak(snr_maps[m][win]))
            found += int((z if metric == "z" else snr_at_truth[-1]) >= Z_THRESHOLD)
        n = len(truth["particles"][m])
        per_image.append({"found": found, "particles": n})
        n_found += found
        n_total += n
    zs = np.asarray(z_at_truth, dtype=float)
    return {"all_found": n_found == n_total, "found": n_found, "particles": n_total, "metric": metric,
            "threshold": Z_THRESHOLD,
            "radius_px": DETECT_RADIUS, "z_at_truth_min": float(np.nanmin(zs)) if zs.size else None,
            "z_at_truth_median": float(np.nanmedian(zs)) if zs.size else None, "per_image": per_image,
            "max_z_map": float(np.nanmax(z_maps)), "z_at_truth": [round(v, 2) for v in z_at_truth],
            "snr_at_truth": [round(v, 2) for v in snr_at_truth] or None,
            "snr_at_truth_min": float(np.nanmin(snr_at_truth)) if snr_at_truth else None}


def timing_loop(cfg, run_small, run_full, log):
    """Warm-up, then trials of (short, full). run_small / run_full() -> (seconds, xcorr count, (wall start, wall end))."""
    w0, warm = time.time(), 0
    while warm == 0 or time.time() - w0 < cfg["warmup_s"]:
        run_small()
        warm += 1
    warm_s = time.time() - w0
    log(f"warm-up: {warm} short searches in {warm_s:.1f} s")
    trials = []
    for k in range(cfg["trials"]):
        t, n, span_t = run_small()
        T, N, span_T = run_full()
        rate = (N - n) / (T - t) if T > t else float("nan")
        trials.append({"T_s": T, "N_xcorr": N, "t_s": t, "n_xcorr": n, "steady_xcorr_per_s": rate,
                       "spans": {"short": span_t, "full": span_T}})
        log(f"trial {k + 1}/{cfg['trials']}: full {T:.2f} s ({N} xcorr, {N / T:.0f}/s), short {t:.2f} s ({n}); "
            f"steady {rate:.0f} xcorr/s")
    return {"warmup_runs": warm, "warmup_s": warm_s, "trials": trials}


def summarize(timing, n_rot_full, n_rot_run, startup_s, finish_s):
    """Matching time (full search; extrapolated to the full grid if a subset ran), matching rate, and total time."""
    T = np.array([x["T_s"] for x in timing["trials"]])
    r = np.array([x["steady_xcorr_per_s"] for x in timing["trials"]])
    N = timing["trials"][0]["N_xcorr"]
    N_full = N // n_rot_run * n_rot_full
    T_med, r_med = float(np.median(T)), float(np.median(r))
    match = T_med if n_rot_run == n_rot_full else T_med + (N_full - N) / r_med
    return {"matching_time_s": float(match), "xcorr_per_s": N / T_med, "steady_xcorr_per_s": r_med,
            "startup_s": startup_s, "finish_s": finish_s, "total_time_s": float(startup_s + match + finish_s),
            "measured_search_s": {"median": T_med, "min": float(T.min()), "max": float(T.max()), "xcorr": int(N)},
            "xcorr_full_search": int(N_full), "extrapolated": n_rot_run != n_rot_full}


def save_arrays(cfg, suffix, **arrays):
    """Small extra outputs next to the JSON in work/ (float16 maps for the results notebook)."""
    path = cfg["out"].replace(".json", f".{suffix}.npz")
    np.savez_compressed(path, **arrays)
    return os.path.basename(path)


def write(cfg, record):
    record = {"config": cfg, **record, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(cfg["out"], "w") as f:
        json.dump(record, f, indent=1)


def logger(name):
    def log(msg):
        print(f"[{name}] {msg}", flush=True)
    return log
