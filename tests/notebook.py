"""Build and execute results_<machine>/results.ipynb from results_<machine>/results.json.

    python tests/notebook.py results_M2          (rebuild; run_M2.py / run_RTX.py call build() at the end of a run)

The notebook's header (machine, software, protocol) is written from results.json when it is built; its code cells
read results.json and, for the figures, the simulated images in data/ and the maps in the run's work/ folder (both
git-ignored). The executed notebook keeps its outputs, so it reads the same on GitHub without those files.
"""
import json
import os
import sys

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SETUP = """\
import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%config InlineBackend.figure_format = "png"
plt.rcParams.update({"figure.dpi": 80, "font.size": 9})
pd.set_option("display.width", 200)

R = json.load(open("results.json"))
ROOT = os.environ.get("PERF_TEST_ROOT", os.path.abspath(".."))   # the tm2d_perf_test checkout
WORK = os.path.join(ROOT, R["work_dir"])           # maps of this run (git-ignored)
DATA = os.path.join(ROOT, "data")                  # simulated images (git-ignored)
recs = [r for r in R["configurations"] if "summary" in r]
failed = [r["config"]["name"] for r in R["configurations"] if "summary" not in r]
print(f"{len(recs)} configurations measured" + (f"; FAILED: {failed}" if failed else ""))"""

TABLE = """\
TEMPLATE = {("density", 0): "Density", ("atomic", 0): "Atomic",
            ("density", 8): "Density (constrained)", ("atomic", 8): "Atomic (constrained)"}
rows = []
for r in recs:
    c, s = r["config"], r["summary"]
    rows.append({"box": c["box"], "image": c["size"], "images": c["mics"], "defoci": c["defoci"],
                 "xcorrs": s["xcorr_full_search"], "template": TEMPLATE[(c["template"], c["output_radius"])],
                 "matching_s": s["matching_time_s"], "xcorr_per_s": s["xcorr_full_search"] / s["matching_time_s"],
                 "total_s": s["total_time_s"]})
df = pd.DataFrame(rows)
key = ["box", "image", "images", "defoci", "xcorrs"]
cols = [t for t in TEMPLATE.values() if t in set(df.template)]
speed = df.pivot_table(index=key, columns="template", values=["matching_s", "xcorr_per_s"])
speed = speed.reindex(columns=pd.MultiIndex.from_product([["matching_s", "xcorr_per_s"], cols]))
speed = speed.swaplevel(axis=1)[cols]
for t in cols:
    speed[(t, "matching_s")] = speed[(t, "matching_s")].round(2)
    speed[(t, "xcorr_per_s")] = speed[(t, "xcorr_per_s")].round().astype("Int64")
speed"""

LATEX = """\
device = recs[0]["device"].replace("NVIDIA ", "").replace("Apple ", "") if recs else R["machine"]
for idx, row in speed.iterrows():
    cells = [device, *[f"{v}" for v in idx]]
    for t in cols:
        T, r = row[(t, "matching_s")], row[(t, "xcorr_per_s")]
        cells += ["-", "-"] if pd.isna(T) else [f"{T:.2f}", f"{r:.0f}"]
    print(" & ".join(cells) + r" \\\\")"""

STARTUP = """\
q = []
for r in R["configurations"]:
    c = r["config"]
    if "summary" not in r:
        q.append({"configuration": c["name"], "status": r.get("error", "failed")})
        continue
    s, d, m = r["summary"], r["detection"], r["monitor"]
    q.append({"configuration": c["name"], "start-up s": round(s["startup_s"], 1), "matching s": round(s["matching_time_s"], 2),
              "finish s": round(s["finish_s"], 2), "total s": round(s["total_time_s"], 2),
              "trials s": ", ".join(f"{t['T_s']:.2f}" for t in r["timing"]["trials"]),
              "K": r["plan"]["K"], "found": f"{d['found']}/{d['particles']}", "min z": round(d["z_at_truth_min"], 1),
              "clean": m["clean"]})
pd.DataFrame(q).set_index("configuration")"""

FIG_256 = """\
import mrcfile

def show(ax, img, title, **kw):
    ax.imshow(img, cmap="gray", **kw); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])

name = "tm2d_density_polI_256_m1_d1"
maps = os.path.join(WORK, name + ".maps.npz")
tmpl = os.path.join(WORK, name + ".template.npz")
mic = os.path.join(DATA, "sim_256_polI.mrc")
if all(os.path.exists(p) for p in (maps, tmpl, mic)):
    with mrcfile.open(mic, permissive=True) as f:
        img = np.asarray(f.data[0], np.float32)
    z = np.load(maps)["z"].astype(np.float32)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    show(ax[0], img, "simulated image 1 (256$^2$)")
    show(ax[1], np.load(tmpl)["template"], "density template, 1 rotation")
    im = ax[2].imshow(z, cmap="magma"); ax[2].set_title("z-score map"); ax[2].set_xticks([]); ax[2].set_yticks([])
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.tight_layout()
else:
    print("maps or simulated images not on this machine; the figure is the one saved in the notebook")"""

FIG_4096 = """\
name = "tm2d_density_polI_4096_m1_d1"
maps = os.path.join(WORK, name + ".maps.npz")
mic = os.path.join(DATA, "sim_4096_polI.mrc")
truth = os.path.join(DATA, "sim_4096_polI.json")
if all(os.path.exists(p) for p in (maps, mic, truth)):
    import mrcfile
    with mrcfile.open(mic, permissive=True) as f:
        img = np.asarray(f.data[0], np.float32)
    b = 8                                                    # 4096 -> 512 for display
    small = img.reshape(img.shape[0] // b, b, img.shape[1] // b, b).mean((1, 3))
    centers = np.array([p["center_rc"] for p in json.load(open(truth))["particles"][0]])
    z = np.load(maps)["z"].astype(np.float32)
    zs = z[: z.shape[0] // b * b, : z.shape[1] // b * b].reshape(z.shape[0] // b, b, z.shape[1] // b, b).max((1, 3))
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
    ax[0].imshow(small, cmap="gray"); ax[0].set_title("simulated image 1 (4096$^2$, binned 8x)")
    ax[0].scatter(centers[:, 1] / b, centers[:, 0] / b, s=60, facecolors="none", edgecolors="tab:orange", lw=1)
    im = ax[1].imshow(zs, cmap="magma"); ax[1].set_title("z-score map (max over 8 x 8 bins)")
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
else:
    print("maps or simulated images not on this machine; the figure is the one saved in the notebook")"""


def header(R):
    m, recs = R["meta"], R["configurations"]
    env = m.get("tm2d_env", {})
    sim = next(iter(m.get("simulations", {}).values()), {})
    git = lambda g: f"`{g['commit'][:7]}`" + (f" ({g['modified_files']} modified files)" if g and g.get("modified_files") else "") if g else "?"
    sizes = sorted({r["config"]["size"] for r in recs})
    per_size = {int(k): v for k, v in m["defaults"]["trials"].items()}     # JSON keys are strings
    trials = ", ".join(f"{per_size[s]} at {s}²" for s in sizes)
    lines = [
        f"# tm2d speed benchmark: {R['machine']}",
        "",
        f"Run on **{m['host']}** ({next((r['device'] for r in recs if 'device' in r), '?')}), "
        f"{m['started_at'][:16].replace('T', ' ')} to {m.get('finished_at', '?')[:16].replace('T', ' ')}. "
        + ("Standard protocol." if m.get("full_protocol") else "**Not the standard protocol** (options changed: see `argv` in results.json)."),
        "",
        "| | |",
        "|---|---|",
        f"| tm2d | {git(env.get('tm2d_git'))} |",
        f"| tm2d-utils | {git(env.get('tm2d_utils_git'))} |",
        f"| tm2d_perf_test | {git(m.get('perf_test_git'))} |",
        f"| vkdispatch, numpy, Python | {env.get('vkdispatch', '?')}, {env.get('numpy', '?')}, {env.get('python', '?')} |",
        f"| simulation | {sim.get('molecule', '?')} ({sim.get('structure', '?')}, {sim.get('symmetry', '?')}), "
        f"{sim.get('pixel_size_A', '?')} Å/px, {sim.get('dose_e_per_A2', '?')} e/Å², seed {sim.get('seed', '?')} |",
        f"| protocol | timed trials per configuration: {trials}; median reported |",
        "",
        "**Times.** *Matching* is the search alone (`Plan.run` until the GPU is idle), the median over the trials. "
        "*Total* adds the start-up (imports, data, whitening, template, compiled plan) and collecting the maps: one "
        "script running this search, without the warm-up. Xcorrs/s = cross-correlations (images x rotations x defoci) "
        "per second of matching.",
    ]
    return "\n".join(lines)


def build(results_dir, execute=True):
    results_dir = os.path.abspath(results_dir)
    with open(os.path.join(results_dir, "results.json")) as f:
        R = json.load(f)
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [md(header(R)), code(SETUP),
             md("## Speed\n\nMatching time (s) and cross-correlations per second, one row per batch setting, one column pair per template type."),
             code(TABLE),
             md("Rows for the LaTeX table (device, template box, image size, images, defoci, xcorrs, then time and "
                "xcorr/s per template type):"),
             code(LATEX),
             md("## Every configuration\n\nStart-up, matching, finish and total time; the individual trials; the "
                "template batch size K that ran; whether every simulated particle was found (z ≥ 7 within 3 px of "
                "its true center) and the weakest one's z; and whether the monitor saw another busy process during "
                "the trials (`clean`)."),
             code(STARTUP),
             md("## Example: 256² search"), code(FIG_256)]
    if any(r["config"]["size"] == 4096 for r in R["configurations"]):
        cells += [md("## Example: 4096² search\n\nTrue particle centers circled."), code(FIG_4096)]
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if execute:
        os.environ["PERF_TEST_ROOT"] = ROOT      # the kernel inherits it: data/ and work/ for the figures
        NotebookClient(nb, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": results_dir}}).execute()
    path = os.path.join(results_dir, "results.ipynb")
    nbformat.write(nb, path)
    return path


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "results_M2"))
