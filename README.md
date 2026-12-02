# tm2d_perf_test

Speed benchmarks for [tm2d](https://github.com/sharhar/tm2d) on two machines:

| Test | Machine | Searches | Time | Results |
|---|---|---|---|---|
| `run_M2.py` | MacBook Air, Apple M2 | 256² (16 configurations) | about 3 h | `results_M2/` |
| `run_RTX.py` | Linux workstation, NVIDIA RTX 6000 Ada | 256² and 4096² (24 configurations) | about 8.5 h | `results_RTX/` |

Each test simulates its own images from a fixed seed, runs the searches, checks that every simulated particle was
found, and writes three files to its results folder:

- `results.json`: the timings of every configuration, plus what is needed to reproduce them (machine, software
  versions, git commits, simulation recipe and data checksums, monitor summaries);
- `log.txt`: the run's log;
- `results.ipynb`: a short notebook with the speed table, per-configuration details and example searches.

Only these folders are committed. Simulated data, maps and raw per-run outputs stay local (see `.gitignore`).

```
run_M2.py, run_RTX.py   the two tests
data/                   sim_256.py, sim_4096.py (+ simlib.py): simulate the test images and the template volume;
                        4c3h.pdb (RNA polymerase I, PDB 4C3H)
tests/                  benchlib.py (driver), worker_tm2d.py (one configuration per process), workerlib.py,
                        notebook.py (builds results.ipynb)
results_M2/, results_RTX/
work/                   raw outputs of each run (git-ignored)
```

## Setup

Python ≥ 3.10, a working Vulkan driver (MoltenVK on macOS), and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

To test unreleased tm2d / tm2d-utils, install them from local clones first (`pip install -e ../tm2d ../tm2d-utils`).
Every results file records which files and git commits of tm2d and tm2d-utils were imported.

## Running

Run with the tm2d environment's Python:

```bash
python run_M2.py                 # MacBook: plugged in, other applications closed
python run_RTX.py --gpu 0        # workstation: nvidia-smi GPU index
```

`run_RTX.py` refuses to start if another process is using the chosen GPU. On the Mac, other GPU users cannot be seen
without root, so keep the machine otherwise idle.

Useful options (`--help` lists them all):
- `--dry-run`: list the configurations without running them.
- `--only <text>`: run only the configurations whose name contains the text.
- `--max-rot <n>`: search only the first n rotations and extrapolate to the full grid (quick checks).
- `--results-dir <dir>`: write somewhere other than `results_<machine>/`, e.g. for a quick check.
- `--tm2d-tree <path>`: put a tm2d checkout first on the import path.

A run with any option changed from its default (other than the GPU or device choice) is marked "not the standard
protocol" in `results.json` and in the notebook. To rebuild a notebook from its `results.json`:
`python tests/notebook.py results_M2`.

## The benchmark

- **Target:** yeast RNA polymerase I (PDB 4C3H, 14 subunits, 34,552 atoms; a crystal structure with disordered
  gaps), searched in C1: 316,416 rotations (healpix, 3.5° in and out of plane).
- **Pixel size:** 1.5 Å, so the whole particle (at most 138 px across) plus its CTF delocalization (235 px in all)
  fits the 256 px template box.
- **Images:**
  - 256² images with one centered particle, searched with a 256 px template box;
  - 4096² images with 40 particles, all fully inside the image, searched with a 512 px box (RTX only).
- **Templates:** atomic (projected from the atoms) and density (a 3D map of the atoms as Gaussians).
- **Batches:** 1 or N images × 1 or N defoci (12,000 + 25 i Å): N = 8. At 4096² one buffer holds images ×
  templates per batch (K) × defoci per pass (D) correlation maps of 64 MiB, at most 63 under vkdispatch 0.1.0's
  4 GiB limit. The default K = 8 does not fit 8 images, so the 4096² searches with a batch of 8 use
  `template_batch_size` 7: D = 8 for 1 image × 8 defoci (one pass), D = 1 with 8 images. The values are `BATCH` and
  `K_OVERRIDE` in `tests/benchlib.py`.
- **Constrained search** (256² only): cross-correlations evaluated only in the central 16 × 16 pixels
  (`output_radius` 8).
- **Search settings:** tm2d's defaults (image-side CTF, `template_batch_size` 8, radial whitening weights), except
  K = 7 in the 4096² searches with a batch of 8. If a
  configuration's buffers exceed the device limit, K is reduced by 1 until it fits; `results.json` records
  this under `plan.K_fallbacks`.

## Protocol

Each configuration runs in a fresh process:

1. **Start-up, timed:** imports, reading the data, whitening weights, template, compiled plan.
2. **Warm-up, untimed:** repeated short searches, 30 s at 256² and 120 s at 4096², to reach the loaded GPU clock and
   temperature.
3. **Timed trials:** 3 at 256² (the median is reported), 1 at 4096². Each trial is a short search and a full search.
4. **Finish, timed:** collecting the MIP and z-score maps.
5. **Check:** every simulated particle must be found, z ≥ 7 within 3 px of its true center.

A background monitor records the machine throughout. A configuration is flagged if another process was busy during
its trials, or (on the Mac) if the laptop ran on battery.

| Quantity | Definition |
|---|---|
| matching time | the full search (`Plan.run` until the GPU is idle); median over the trials |
| xcorr/s | cross-correlations (images × rotations × defoci) per second of matching |
| total time | start-up + matching + finish: one script running this search, without the warm-up |

When a run searches only part of the rotation grid (`--max-rot`), its matching time is extrapolated to the full grid
with the steady rate *r* = (N − n) / (T − t) from the full search (N cross-correlations in time T) and the short
search (n in t): T + (N_full − N) / r. The standard protocol always searches the full grid.

## Reproducing the data

The simulated data is not stored in the repository; the tests regenerate it with `data/sim_*.py` when it is missing.

- **Images:** made with tm2d's atomic projection and CTF, plus shot noise at 50 e/Å² and extra white noise. The extra
  noise is set so that the weakest particles sit around z 10–15, all above the detection threshold of 7.
- **Orientations:** particle orientations are points of the search grid.
- **Randomness:** the only random parts are the particle centers, each particle's orientation and the noise. They are
  drawn from one generator, `numpy.random.default_rng(SEED)` (PCG64), image by image and in that order. `SEED = 0`
  is set in `data/simlib.py`.

Each simulation records its recipe in `data/sim_<size>_polI.json`, and every `results.json` copies it: the seed,
numpy version, dose, noise, CTF, device, the tm2d / tm2d-utils / repository commits, and a SHA-256 of each output
array. The hash is of the array, because MRC headers contain a creation time. Someone regenerating the data can
compare their hashes with a published run's. Another numpy version or GPU may change the last bits of the projections
or the noise, which the hashes reveal.

## Combining results from both machines

Clone the three repositories on each machine, run that machine's test, and commit its results folder. The two tests
write to different folders, so their commits merge without conflicts.
