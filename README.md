# tm2d_perf_test

Speed benchmarks for tm2d: simulated micrographs, timed searches, and results saved as JSON.

```
data/      sim_256.py, sim_4096.py (+ simlib.py): simulate the test images and template volumes
           apoferritin.pdb (6z6u, O symmetry), ribosome.cif (4v6x, C1)
tests/     run_nvidia.py (NVIDIA workstation), run_m2.py (Apple silicon laptop)
           benchlib.py (driver), worker_tm2d.py (one configuration per process), workerlib.py
results/   results.ipynb; each run writes results/<suite>_<host>_<date>/
```

## Workflow

1. **Simulate.** `data/sim_256.py` and `data/sim_4096.py` make 8 micrographs per molecule with tm2d's atomic model and
   CTF, plus shot noise at 50 e/Å² and extra white noise. The extra noise is calibrated per molecule and size so that
   the weakest particles sit around z 10–15 (8–15 for apoferritin), all above the detection threshold of 7:
   - 256² images hold one centered particle;
   - 4096² images hold 40 particles, all fully inside the image.

   Particle orientations are points of the search grid. The scripts also write the template volumes and the search
   grid. The drivers run these scripts automatically when the files are missing; the outputs are git-ignored.
2. **Match.** Each configuration runs in a fresh process:
   - start-up, timed: imports, reading the data and structure, whitening weights, template, compiled plan;
   - warm-up, untimed: short searches (2 minutes at 4096²), to reach the loaded GPU clock and temperature;
   - timed full searches;
   - finish, timed: collecting the MIP and z-score maps.

   A background monitor records the GPU, its processes and the CPU load. A record is flagged if another process used
   the GPU during its trials.
3. **Check.** After the trials, every simulated particle must be found: z ≥ 7 within 3 px of its true center.
   - After a rotation subset (e.g. the M2's default 4096² runs), the check uses SNR ≥ 7 instead.
   - The reason: the first rotations of the grid lie close together and many of them correlate with the particle,
     which pushes z far below its full-grid value.
4. **Save.** Each configuration writes `results/<suite>_<host>_<date>/<configuration>.json`. The folder also holds
   `meta.json` (machine, GPU, software versions, git commits), `summary.txt`, `log.txt` and the monitor logs.
   Single-micrograph configurations also save their maps and a template image (`.maps.npz`, git-ignored).
5. **Look.** `results/results.ipynb` shows:
   - an example micrograph of each size;
   - the templates;
   - the speed table;
   - an example search with true and detected particle positions, and z-score against SNR.

## Reproducing the data

The simulated data is not stored in the repository; `data/sim_*.py` regenerate it.

The only random parts of a simulation are:
- the particle centers;
- each particle's orientation within the pose pool;
- the noise.

They are drawn from one generator, `numpy.random.default_rng(SEED)` (PCG64), image by image and in that order.
`SEED = 0` is set in `data/simlib.py`, and `--seed` overrides it. The projections and the template volumes are
deterministic.

Every simulation records its recipe in `data/sim_<size>_<molecule>.json`:
- the seed and the generator;
- the numpy version;
- dose, noise and CTF;
- the device;
- the tm2d, tm2d-utils and repository commits;
- a SHA-256 of each output's data.

The data hash is of the array: MRC headers contain a creation time, so file checksums always differ. Every benchmark
run copies this record into its `meta.json` and per-configuration JSON files. Someone cloning the repository can
therefore regenerate the data and compare their `sha256_data` with a published run's.

Two regenerations on the same machine gave bit-identical arrays. Another numpy version or GPU may change the last bits
of the projections or the noise stream, which the hashes reveal.

## Reported numbers

| Quantity | Definition |
|---|---|
| matching time | the full search (`Plan.run` until the GPU is idle); median over the trials |
| xcorr/s | cross-correlations (micrographs × rotations × defoci) per second of matching |
| total time | start-up + matching + finish: one script running this search, without the warm-up |

When a run searches only part of the rotation grid, its matching time is extrapolated to the full grid with the
steady rate *r* = (N − n) / (T − t). This rate comes from the full search (N cross-correlations in time T) and a
short search (n in t) run in each trial. The extrapolated matching time is T + (N_full − N) / r.

## Suites

| Suite | Molecule | Configurations |
|---|---|---|
| `paper` | ribosome, C1 (316,416 rotations) | manuscript grid: atomic and density templates; 256² with 256 box (output radius 0 or 8) and 4096² with 512 box; 1 or 8 micrographs; 1 or 8 defoci (24) |
| `apoferritin` | apoferritin, O (14,008 rotations) | 4096², 512 box, 1 or 8 micrographs, 1 or 8 defoci, atomic and density templates (8) |

- **Search grid:** healpix at 3.5° in and out of plane.
- **Defoci:** 12,000 + 25 i Å.
- **Pixel size:** 1.0 Å for apoferritin, 1.5 Å for the ribosome, so the ribosome fits the 256 box.
- **Trials:** 3 per 256² configuration; 1 per 4096² configuration after a 120 s warm-up.
- **4096² rotations, NVIDIA:** `run_nvidia.py` searches the full grid. The paper suite's 4096² searches take about
  8 h in total on an RTX 6000 Ada, of which the 8 × 8 searches take 3.2 h each.
- **4096² rotations, M2:** `run_m2.py` searches the first 4,096 rotations and extrapolates. Use `--max-rot-4096 0` to
  search the full grid there too.

## Running

Run the drivers with the tm2d environment's Python.

```bash
python tests/run_nvidia.py --suite paper --gpu 0          # NVIDIA workstation, nvidia-smi GPU 0
python tests/run_m2.py --suite paper                      # laptop
jupyter notebook results/results.ipynb                    # newest paper_* run, or set RUN in the first cell
```

Options:
- `--tm2d-tree <path>`: put a tm2d checkout first on the import path.
- `--only <text>`: run only the configurations whose name contains the text.
- `--dry-run`: list the configurations without running them.
- `--trials-256`, `--trials-4096`: timed trials per configuration.
- `--warmup-256`, `--warmup-4096`: warm-up seconds.
- `--max-rot-256`, `--max-rot-4096`: rotation subset sizes (0 = full grid).
- `--n-small`: rotations in the short search.
- `--K`: `template_batch_size`.
- `PERF_RESULTS_DIR=<dir>`: write and read the run folders somewhere other than `results/`, for test runs.

tm2d runs with its defaults: image-side CTF, `template_batch_size` 8, radial whitening weights. When a configuration's
buffers exceed the device limit (8 × 4096² micrographs), K is halved until it fits; the JSON records this under
`plan.K_fallbacks`.
