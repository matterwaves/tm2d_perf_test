"""Shared code for sim_256.py and sim_4096.py: simulate the benchmark micrographs and template volumes.

Images are made with tm2d itself (tm2d_utils.simulate.pdf_from_coords_and_pose: the atomic projection with the CTF,
background 1), shot noise at DEFAULT_DOSE, and extra white noise, so they run anywhere tm2d runs. The extra noise
variance is `noise` x the shot-noise variance of the background (per molecule, MOLECULES[...]["noise"]), set so the
weakest particles have a z-score of about 10-15 in a full-grid search: realistic, yet every particle is detected (z of
at least 7), which each benchmark run checks after its timed trials (tests/workerlib.py).

Particle orientations are grid points of the search itself (the first POSE_POOL rotations of the 3.5 deg healpix grid
for the molecule's symmetry, which every run includes, also with a rotation subset), at the first searched defocus
(DEFOCUS_0), so the search can hit them exactly.

Outputs (data/, git-ignored; regenerate with the sim scripts):
    sim_<size>_<molecule>.mrc       (count, size, size) float32 micrograph stack, voxel size = pixel size
    sim_<size>_<molecule>.json      truth: particle centers (row, col), rotations, defocus; simulation settings
    density_<molecule>_<box>.mrc    template volume (box^3), atoms as Gaussians, for the density template
    rotations_<symmetry>.npy        the search grid (N, 3) Euler angles in degrees (read by the workers)
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Pixel size: the whole particle, plus its CTF delocalization, fits the smallest (256 px) template box.
# polI (4c3h, yeast RNA polymerase I, 14 subunits, crystal structure with disordered gaps) reaches 104 A from its center,
# so at 1.5 A/px it spans at most 138 px of the 256 box; the CTF spreads it by up to ~48 px on each side (geometric
# delocalization at Nyquist, defocus 12,175 A, Cs 2.7 mm), 235 px in all. At 1.4 A/px it would not fit.
MOLECULES = {
    "polI": {"structure": "4c3h.pdb", "pixel_size": 1.5, "symmetry": "C1", "noise": {256: 25.0, 4096: 17.0}},  # 4c3h
}
# "noise" per image size: extra white-noise variance / background shot-noise variance, chosen so the weakest particles
# sit around z 10-15, all above the detection threshold of 7. Model: SNR^2 = A / (c + noise).
# polI, 1.5 A/px:
#   256^2 calibrated on 2026-12-02 (RTX, full-grid searches of all 8 images): noise 25 gives a weakest particle of
#   z 10.1 / SNR 12.1 (density template) and z 11.8 / SNR 13.4 (atomic).
#   4096^2 calibrated on 2026-12-02 (RTX, full-grid searches of all 8 images, 320 particles): noise 17 gives a weakest
#   particle of z 10.1 / SNR 13.3 (density) and z 13.0 / SNR 15.6 (atomic).
ANG_STEP = 3.5          # deg, healpix out-of-plane and in-plane step of the search grid
DEFOCUS_0 = 12000.0     # A, first searched defocus (defoci are 12000 + 25 i)
DEFOCUS_STEP = 25.0
POSE_POOL = 1024        # particle rotations are drawn from the first POSE_POOL grid rotations
DEFAULT_DOSE = 50.0     # e/A^2
# Seed of the only random number generator of the simulation, numpy.random.default_rng(SEED) (PCG64). It draws, image
# by image and in this order: the particle centers (rejection sampling, 4096^2 only), each particle's rotation index
# in the pose pool, then the image's noise field (one standard_normal call). The projections themselves are
# deterministic. The seed, numpy version and SHA-256 of every output's data (sha256()) are written to
# sim_<size>_<molecule>.json and copied into every benchmark record, so a later run can check that it regenerated
# bit-identical data (two regenerations on the same machine gave identical arrays).
SEED = 0


def structure_path(molecule):
    return os.path.join(HERE, MOLECULES[molecule]["structure"])


def load_coords(molecule):
    import tm2d_utils as tu
    return np.asarray(tu.load_coords_from_pdb(structure_path(molecule)), dtype=np.float32)


def search_rotations(symmetry):
    """The benchmark's search grid (N, 3) Euler angles in degrees: healpix, ANG_STEP in and out of plane."""
    import tm2d_utils as tu
    return np.asarray(tu.get_orientations_healpix(angular_step_size=ANG_STEP, psi_step_size=ANG_STEP,
                                                  region=tu.OrientationRegion(symmetry=symmetry)))


def ctf_params(defocus=DEFOCUS_0):
    import tm2d_utils as tu
    return tu.ctf_like_krios(defocus=defocus)


def sha256(path):
    """SHA-256 of the data: the array of an .mrc / .npy file (as little-endian float32 / its own dtype; the MRC header
    holds a creation time, so the file bytes differ between otherwise identical runs), the bytes of any other file."""
    import hashlib
    if path.endswith(".mrc"):
        import mrcfile
        with mrcfile.open(path, permissive=True) as m:
            return hashlib.sha256(np.ascontiguousarray(m.data, dtype="<f4").tobytes()).hexdigest()
    if path.endswith(".npy"):
        return hashlib.sha256(np.ascontiguousarray(np.load(path)).tobytes()).hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def software_info():
    """Versions and git commits of what the simulation ran with."""
    import subprocess
    import tm2d
    import tm2d_utils
    import vkdispatch as vd

    def git(path):
        try:
            run = lambda *a: subprocess.run(["git", "-C", path, *a], capture_output=True, text=True, check=True).stdout.strip()
            return {"commit": run("rev-parse", "HEAD"),
                    "modified_files": len(run("status", "--porcelain", "--untracked-files=no").splitlines())}
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    return {"numpy": np.__version__, "vkdispatch": vd.__version__,
            "tm2d": {"file": tm2d.__file__, "git": git(os.path.dirname(tm2d.__file__))},
            "tm2d_utils": {"file": tm2d_utils.__file__, "git": git(os.path.dirname(tm2d_utils.__file__))},
            "tm2d_perf_test": {"git": git(HERE)}}


def write_mrc(path, data, pixel_size):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(data, dtype=np.float32))
        m.voxel_size = pixel_size


def density_volume(coords, box, pixel_size, sigma_A=1.0):
    """Atoms as Gaussians (sigma_A) on a box^3 grid, array order (z, y, x) with x = coords[:, 0]; center voxel box//2."""
    edges = (np.arange(box + 1) - box // 2 - 0.5) * pixel_size
    hist, _ = np.histogramdd(coords[:, [2, 1, 0]], bins=(edges, edges, edges))
    f = [np.fft.fftfreq(box)] * 2 + [np.fft.rfftfreq(box)]
    s2 = f[0][:, None, None] ** 2 + f[1][None, :, None] ** 2 + f[2][None, None, :] ** 2
    g = np.exp(-2.0 * (np.pi * sigma_A / pixel_size) ** 2 * s2)
    return np.fft.irfftn(np.fft.rfftn(hist.astype(np.float32)) * g, s=hist.shape).astype(np.float32)


def particle_image(coords, rotation, pixel_size, shape, defocus=DEFOCUS_0):
    """Image of one particle centered at pixel (shape[0]//2, shape[1]//2): 1 + CTF-filtered phase (tm2d, krios CTF)."""
    import tm2d_utils as tu
    return np.asarray(tu.simulate.pdf_from_coords_and_pose(coords, np.asarray(rotation, np.float32).reshape(1, 3),
                                                           ctf_params(defocus), pixel_size, shape), dtype=np.float64)


def place_centers(rng, size, n, margin, min_dist, max_tries=200000):
    """Up to n centers at least `margin` px from the edges and `min_dist` px apart (rejection sampling)."""
    out = []
    for _ in range(max_tries):
        if len(out) == n:
            break
        c = rng.integers(margin, size - margin, size=2)
        if all((c[0] - o[0]) ** 2 + (c[1] - o[1]) ** 2 >= min_dist ** 2 for o in out):
            out.append((int(c[0]), int(c[1])))
    return out


def simulate(size, box, max_particles, args):
    """Simulate args.count micrographs of size^2 (particles fully inside, so the valid-mode search scores them) and
    the box^3 template volume."""
    import vkdispatch as vd
    vd.make_context(device_ids=[args.device])
    mol = MOLECULES[args.molecule]
    px = mol["pixel_size"]
    t0 = time.time()
    coords = load_coords(args.molecule)
    radius_px = float(np.sqrt((coords ** 2).sum(1)).max()) / px
    grid = search_rotations(mol["symmetry"])
    np.save(os.path.join(HERE, f"rotations_{mol['symmetry']}.npy"), grid)   # the search grid, read by the workers
    pool = grid[:POSE_POOL]
    rng = np.random.default_rng(args.seed)
    print(f"seed {args.seed} (numpy {np.__version__} default_rng, PCG64)", flush=True)
    dose_px = args.dose * px ** 2           # e / pixel
    noise = mol["noise"].get(size, max(mol["noise"].values())) if args.noise is None else args.noise
    if size == box:                         # particle box: one centered particle per image
        centers_fn = lambda: [(size // 2, size // 2)]
        patch = size
    else:                                   # micrograph: particles fully inside the image, not overlapping
        centers_fn = lambda: place_centers(rng, size, max_particles, margin=box // 2 + 1, min_dist=2 * radius_px + 4)
        patch = box                         # CTF delocalization at 12,000 A stays inside the template box
    w = int(0.08 * patch)
    ramp = np.ones(patch)
    ramp[:w] = 0.5 - 0.5 * np.cos(np.pi * np.arange(w) / w)
    ramp[patch - w:] = ramp[:w][::-1]
    taper = ramp[:, None] * ramp[None, :]
    stack = np.empty((args.count, size, size), np.float32)
    truth = []
    for i in range(args.count):
        img = np.ones((size, size))
        parts = []
        for (cy, cx) in centers_fn():
            k = int(rng.integers(len(pool)))
            p = particle_image(coords, pool[k], px, (patch, patch)) - 1.0
            if patch < size:            # no step at the patch border: zero edge mean, cosine taper over the outer 8%
                edge = np.concatenate([p[0], p[-1], p[1:-1, 0], p[1:-1, -1]])
                p = (p - edge.mean()) * taper
            y0, x0 = cy - patch // 2, cx - patch // 2
            ys, xs = slice(max(y0, 0), min(y0 + patch, size)), slice(max(x0, 0), min(x0 + patch, size))
            img[ys, xs] += p[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
            parts.append({"center_rc": [cy, cx], "rotation_index": k, "rotation_deg": [float(a) for a in pool[k]],
                          "defocus_A": DEFOCUS_0})
        # shot noise (Gaussian approximation of Poisson), in electrons per pixel
        var = dose_px * np.clip(img, 0, None) + noise * dose_px      # shot noise + extra white noise
        stack[i] = dose_px * img + np.sqrt(var) * rng.standard_normal(img.shape)
        truth.append(parts)
        print(f"  image {i + 1}/{args.count}: {len(parts)} particle(s)", flush=True)
    stem = f"sim_{size}_{args.molecule}"
    write_mrc(os.path.join(HERE, stem + ".mrc"), stack, px)
    vol = density_volume(coords, box, px)
    write_mrc(os.path.join(HERE, f"density_{args.molecule}_{box}.mrc"), vol, px)
    files = [stem + ".mrc", f"density_{args.molecule}_{box}.mrc", f"rotations_{mol['symmetry']}.npy", mol["structure"]]
    with open(os.path.join(HERE, stem + ".json"), "w") as f:
        json.dump({"molecule": args.molecule, "structure": mol["structure"], "symmetry": mol["symmetry"],
                   "pixel_size_A": px, "size": size, "template_box": box, "count": args.count, "dose_e_per_A2": args.dose,
                   "extra_noise_rel_var": noise, "seed": args.seed,
                   "rng": "numpy.random.default_rng(seed), PCG64; per image: particle centers, rotation indices, "
                          "noise field (see simlib.SEED)",
                   "defocus_A": DEFOCUS_0, "ctf": "tm2d_utils.ctf_like_krios", "pose_pool": POSE_POOL,
                   "ang_step_deg": ANG_STEP, "device": vd.get_devices()[args.device].device_name,
                   "software": software_info(), "sha256_data": {name: sha256(os.path.join(HERE, name)) for name in files},
                   "particles": truth}, f, indent=1)
    n = sum(len(p) for p in truth)
    print(f"{stem}.mrc: {args.count} x {size}^2, {n} particles, dose {args.dose} e/A^2 at {px} A/px, seed {args.seed}; "
          f"density_{args.molecule}_{box}.mrc; {time.time() - t0:.0f} s")


def main(size, box, max_particles):
    ap = argparse.ArgumentParser(description=f"Simulate the {size}^2 benchmark micrographs (and the {box}^3 template).")
    ap.add_argument("--molecule", choices=sorted(MOLECULES), required=True)
    ap.add_argument("--count", type=int, default=8, help="micrographs (benchmarks use the first 1 or 8)")
    ap.add_argument("--dose", type=float, default=DEFAULT_DOSE, help="e/A^2 (default %(default)s)")
    ap.add_argument("--noise", type=float, default=None,
                    help="extra white-noise variance / background shot-noise variance (default: per molecule)")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed (default %(default)s; see simlib.SEED)")
    ap.add_argument("--device", type=int, default=0, help="vkdispatch device index")
    simulate(size, box, max_particles, ap.parse_args())
