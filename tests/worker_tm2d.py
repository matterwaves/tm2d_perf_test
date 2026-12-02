"""One tm2d benchmark configuration (started by benchlib.py; protocol in workerlib.py).

    python -I worker_tm2d.py <config.json>
    python -I worker_tm2d.py --probe [tm2d tree]       print versions and the Vulkan devices as JSON

Config keys: template (atomic|density), molecule, symmetry, size, box, mics, defoci, output_radius (0 = full map),
max_rotations (0 = full grid), n_small, trials, warmup_s, K (template_batch_size; null = 8, reduced by 1 until the
buffers fit), D (ctf_batch_size, defoci per pass; absent or null = tm2d's choice), vk_device, tm2d_tree (null = the
environment's tm2d), out.
The search is tm2d's default setup: ResultsPixel, ComparatorCrossCorrelation with radial whitening weights w = 1/P
from each micrograph (tm2d_utils.whitening_radial_weights), Plan defaults (image-side CTF when available).
With one micrograph, the worker also saves (untimed) its z-score and MIP maps and an example template image
(<name>.maps.npz, <name>.template.npz) for results_<machine>/results.ipynb.
"""
import time

T_PROCESS = time.time()    # start-up is timed from here (before the imports)

import os   # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def probe(tree):
    import json
    if tree:
        sys.path.insert(0, tree)
    import numpy as np
    import vkdispatch as vd
    import tm2d
    import tm2d_utils as tu
    from workerlib import git_info
    devs = [{"index": i, "name": d.device_name, "uuid": d.uuid.hex() if getattr(d, "uuid", None) else None}
            for i, d in enumerate(vd.get_devices())]
    print(json.dumps({"python": sys.version.split()[0], "numpy": np.__version__, "vkdispatch": vd.__version__,
                      "tm2d_file": tm2d.__file__, "tm2d_git": git_info(os.path.dirname(tm2d.__file__)),
                      "tm2d_utils_file": tu.__file__, "tm2d_utils_git": git_info(os.path.dirname(tu.__file__)),
                      "vk_devices": devs}))


def main():
    import workerlib as wl
    cfg = wl.load_config()
    if cfg.get("tm2d_tree"):
        sys.path.insert(0, cfg["tm2d_tree"])
    import numpy as np
    import vkdispatch as vd
    vd.make_context(multi_queue=True, device_ids=[cfg["vk_device"]])
    import tm2d
    import tm2d_utils as tu
    import simlib
    log = wl.logger(cfg["name"])

    # ---- start-up: data, whitening, template, plan (compiled)
    mics, truth = wl.load_micrographs(cfg)
    px = truth["pixel_size_A"]
    rot_full, rot_run, rot_small = wl.rotations(cfg)
    dfs = wl.defoci(cfg)
    ctf = simlib.ctf_params(defocus=None)
    make = lambda r: tm2d.make_param_set(tm2d.make_ctf_set(ctf, defocus=dfs), rotations=r, pixel_sizes=np.array([px]))
    p_run, p_small = make(rot_run), make(rot_small)
    data = mics - mics.mean(axis=(1, 2), keepdims=True)
    weights = tu.whitening_radial_weights(data, pixel_size=px)
    orad = cfg["output_radius"] or None
    if cfg["template"] == "atomic":
        template = tm2d.TemplateAtomic(shape=(cfg["box"], cfg["box"]), atomic_coords=simlib.load_coords(cfg["molecule"]))
    else:
        import mrcfile
        with mrcfile.open(os.path.join(wl.DATA, f"density_{cfg['molecule']}_{cfg['box']}.mrc"), permissive=True) as m:
            vol = np.asarray(m.data, dtype=np.float32)
        template = tm2d.TemplateDensity(vol, px, padding_factor=1)   # x2 padding of 512^3 exceeds the 4 GiB buffer limit
    K = cfg.get("K") or 8
    fallbacks = []
    while True:
        try:
            results = tm2d.ResultsPixel(data.shape, output_radius=orad)
            plan = tm2d.Plan(template, tm2d.ComparatorCrossCorrelation(data.shape, template.get_shape()), results,
                             ctf_params=ctf, template_batch_size=K, output_radius=orad,
                             ctf_batch_size=cfg.get("D"))
            plan.set_data(data, weights)
            plan.prepare(p_run)
            break
        except ValueError as e:      # a buffer above the device limit: smaller batches (recorded)
            if K == 1 or "needs" not in str(e):
                raise
            fallbacks.append({"K": K, "error": str(e)[:300]})
            log(f"K={K} does not fit ({str(e)[:120]}...); trying K={K - 1}")
            K -= 1
    vd.queue_wait_idle()
    startup_s = time.time() - T_PROCESS
    log(f"start-up {startup_s:.1f} s: mode {plan.mode}, K {K}, D {getattr(plan, 'ctf_batch_size', None)}; "
        f"{len(rot_run)} of {len(rot_full)} rotations x {len(dfs)} defoci x {cfg['mics']} micrograph(s)")

    # ---- warm-up and timed searches
    def search(params):
        plan.reset()
        vd.queue_wait_idle()
        w0, t0 = time.time(), time.perf_counter()
        plan.run(params, enable_progress_bar=False, compile_results=False)
        vd.queue_wait_idle()
        return time.perf_counter() - t0, params.get_total_count() * cfg["mics"], (w0, time.time())

    timing = wl.timing_loop(cfg, lambda: search(p_small), lambda: search(p_run), log)

    # ---- finish: results of the last full search to the host
    t0 = time.perf_counter()
    results.compile_results(p_run.get_total_count())
    z = np.asarray(results.get_zscore(), dtype=np.float32)[:cfg["mics"]]
    mip = np.asarray(results.get_mip(), dtype=np.float32)[:cfg["mics"]]
    finish_s = time.perf_counter() - t0

    # ---- check (untimed)
    H, W = data.shape[1:]
    to_idx = (lambda r, c: (r - H // 2 + orad, c - W // 2 + orad)) if orad else (lambda r, c: (r, c))
    det = wl.check_detection(z, truth, cfg["mics"], to_idx, snr_maps=mip,
                             metric="z" if len(rot_run) == len(rot_full) else "snr")
    log(f"detection ({det['metric']} >= {det['threshold']:g}): {det['found']}/{det['particles']} particles "
        f"(at the true centers: min z {det['z_at_truth_min']:.1f}, min SNR {det['snr_at_truth_min']:.1f})")
    summary = wl.summarize(timing, len(rot_full), len(rot_run), startup_s, finish_s)
    log(f"matching {summary['matching_time_s']:.2f} s ({summary['xcorr_per_s']:.0f} xcorr/s), "
        f"total {summary['total_time_s']:.2f} s (start-up {startup_s:.1f} s, finish {finish_s:.2f} s)")

    extra = None
    if cfg["mics"] == 1:            # maps for the results notebook
        extra = wl.save_arrays(cfg, "maps", z=z[0].astype(np.float16), mip=mip[0].astype(np.float16),
                               map_offset=np.array([H // 2 - orad, W // 2 - orad]) if orad else np.array([0, 0]))

    wl.write(cfg, {
        "program": "tm2d", "tm2d_file": tm2d.__file__, "tm2d_git": wl.git_info(os.path.dirname(tm2d.__file__)),
        "tm2d_utils_git": wl.git_info(os.path.dirname(tu.__file__)), "vkdispatch": vd.__version__,
        "device": vd.get_devices()[cfg["vk_device"]].device_name,
        "plan": {"mode": plan.mode, "K": K, "D": getattr(plan, "ctf_batch_size", None), "K_fallbacks": fallbacks,
                 "edges_excluded": bool(results.edges_excluded((H, W)))},
        "rotations_full": len(rot_full), "rotations_run": len(rot_run), "rotations_short": len(rot_small),
        "pixel_size_A": px, "simulation": wl.simulation_record(truth), "timing": timing, "summary": summary,
        "detection": det, "maps_file": extra,
        "ok": det["all_found"]})

    # last, after the record is written: an example template image for the notebook. A standalone make_template can
    # crash intermittently (vkdispatch), so a failure here only loses this image; the driver keeps the record.
    if cfg["mics"] == 1:
        t_img = template.make_template(rotations=rot_run[:1].astype(np.float32), pixel_size=px,
                                       ctf_params=simlib.ctf_params(defocus=simlib.DEFOCUS_0)).read_real(0)[0]
        wl.save_arrays(cfg, "template", template=np.asarray(t_img, np.float32), rotation=rot_run[0])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        probe(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        main()
