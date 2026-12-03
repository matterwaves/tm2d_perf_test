"""Driver code shared by run_M2.py and run_RTX.py (standard library only).

Workflow of a run:
  1. data: the simulated micrographs / volumes / rotation grid are made by data/sim_<size>.py if missing (seeded,
     git-ignored);
  2. every configuration runs in a fresh worker process (worker_tm2d.py; protocol in workerlib.py), one at a time, on
     one GPU; within a group of configurations compared directly (atomic vs density template), the order alternates
     (A B, B A, ...);
  3. a background monitor records the machine during the whole run; each record gets a summary of the monitor during
     its timed trials (power, clocks, temperature, and any other process on the GPU / busy on the CPU);
  4. raw outputs (one JSON per configuration, maps, monitor logs) go to work/<machine>_<host>_<date>/ (git-ignored);
  5. at the end, results_<machine>/ gets results.json (every record plus the run's metadata), log.txt and
     results.ipynb (built and executed by notebook.py). Only results_<machine>/ is meant to be committed.
"""
import datetime
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
DATA = os.path.join(ROOT, "data")
WORK = os.path.join(ROOT, "work")          # raw outputs of every run (git-ignored)
sys.path.insert(0, DATA)
import simlib  # noqa: E402

# ---------------------------------------------------------------------------------------------------- configurations
# (image size, template box): the two fields of view benchmarked
FOV = {256: 256, 4096: 512}


def config(program, template, molecule, size, mics, defoci, output_radius=0, **kw):
    mol = simlib.MOLECULES[molecule]
    name = f"{program}_{template}_{molecule}_{size}_m{mics}_d{defoci}" + (f"_r{output_radius}" if output_radius else "")
    return {"name": name, "program": program, "template": template, "molecule": molecule, "symmetry": mol["symmetry"],
            "size": size, "box": FOV[size], "mics": mics, "defoci": defoci, "output_radius": output_radius, **kw}


# Batch sizes N per image size: images and defoci each take 1 or N, i.e. (1, 1), (1, N), (N, 1), (N, N).
BATCH = {256: 8, 4096: 8}
# template_batch_size (K) per (size, images, defoci), instead of tm2d's default (8). At 4096^2 one buffer holds
# images x K x defoci per pass (D) correlation maps of 64 MiB each, at most 63 under vkdispatch 0.1.0's 4 GiB limit:
# K = 8 does not fit 8 images (64 maps), and K = 7 lets 1 image x 8 defoci run in one pass (56 maps, D = 8; K = 8
# gives D = 4). With 8 images K = 7 gives D = 1.
K_OVERRIDE = {(4096, 1, 8): 7, (4096, 8, 1): 7, (4096, 8, 8): 7}


def suite_groups(sizes, molecule="polI"):
    """The benchmark grid, tm2d only: atomic and density templates; 256^2 images with a 256 box (output radius 0 or 8)
    and 4096^2 images with a 512 box (output radius 0); 1 or N images x 1 or N defoci (N = BATCH[size]). Each group =
    the configurations compared directly (atomic vs density at the same settings)."""
    groups = []
    for size in sizes:
        n = BATCH[size]
        for mics in (1, n):
            for defoci in (1, n):
                kw = {"K": K_OVERRIDE[(size, mics, defoci)]} if (size, mics, defoci) in K_OVERRIDE else {}
                for orad in ((0, 8) if size == 256 else (0,)):
                    groups.append([config("tm2d", t, molecule, size, mics, defoci, orad, **kw)
                                   for t in ("atomic", "density")])
    return groups


def order_groups(groups):
    """Alternate the order within groups (A B, B A, ...) so no configuration always runs first or on a warmer GPU."""
    out = []
    for i, g in enumerate(groups):
        out.extend(g if i % 2 == 0 else g[::-1])
    return out


# ---------------------------------------------------------------------------------------------------- helpers
def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def run_json(cmd, env=None):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"{' '.join(cmd)} failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")


def git_info(path):
    try:
        head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True).stdout.strip()
        return {"commit": head, "modified_files": len(dirty.splitlines()) if dirty else 0}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def ensure_data(configs, python, vk_device, count=8, log=print):
    """Run data/sim_<size>.py for every (size, molecule) whose files are missing or hold too few images."""
    need = {}
    for c in configs:
        need[(c["size"], c["molecule"])] = max(need.get((c["size"], c["molecule"]), 0), c["mics"])
    for (size, mol), mics in sorted(need.items()):
        stem = os.path.join(DATA, f"sim_{size}_{mol}")
        box = FOV[size]
        files = [stem + ".mrc", stem + ".json", os.path.join(DATA, f"density_{mol}_{box}.mrc"),
                 os.path.join(DATA, f"rotations_{simlib.MOLECULES[mol]['symmetry']}.npy")]
        ok = all(os.path.exists(f) for f in files)
        if ok:
            with open(stem + ".json") as f:
                ok = json.load(f)["count"] >= mics
        if not ok:
            log(f"simulating {size}^2 {mol} images ({max(count, mics)})")
            subprocess.run([python, "-I", os.path.join(DATA, f"sim_{size}.py"), "--molecule", mol,
                            "--count", str(max(count, mics)), "--device", str(vk_device)], check=True)


# ---------------------------------------------------------------------------------------------------- monitors
class Monitor:
    """Background sampling of the machine. Subclasses: start(), stop(), summary(spans, worker_pid), meta()."""
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.samples = []          # dicts with "t" (epoch s)
        self._stop = threading.Event()
        self._thread = None

    def _loop(self, period):
        with open(os.path.join(self.out_dir, "monitor.jsonl"), "a") as f:
            while not self._stop.is_set():
                try:
                    s = self.sample()
                    self.samples.append(s)
                    f.write(json.dumps(s) + "\n")
                    f.flush()
                except Exception as e:      # never let monitoring kill the benchmark
                    f.write(json.dumps({"t": time.time(), "monitor_error": str(e)}) + "\n")
                self._stop.wait(period)

    def start(self, period=2.0):
        self._thread = threading.Thread(target=self._loop, args=(period,), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def in_spans(self, spans):
        return [s for s in self.samples if any(a <= s["t"] <= b for a, b in spans)]


def _ancestors(pid):
    """PIDs of pid and its ancestors (Linux /proc)."""
    out = []
    try:
        while pid > 1 and len(out) < 64:
            out.append(pid)
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return out


class NvidiaMonitor(Monitor):
    """nvidia-smi every second (all GPUs, to gpu.csv) and, every `period` s, the compute processes on every GPU (with
    their parent chain, so the worker's own processes are told apart from others), load average and busy CPU processes."""
    GPU_FIELDS = "timestamp,index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw," \
                 "clocks_throttle_reasons.active"

    def __init__(self, out_dir, gpu_index):
        super().__init__(out_dir)
        self.gpu = gpu_index
        self.gpu_uuid = None
        self._smi = None
        self.gpu_rows = []

    def meta(self):
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,power.limit,clocks.max.sm,"
                            "temperature.gpu,pci.bus_id", "--format=csv"], capture_output=True, text=True).stdout
        for line in q.splitlines()[1:]:
            parts = [x.strip() for x in line.split(",")]
            if parts[0] == str(self.gpu):
                self.gpu_uuid = parts[2]
        return {"nvidia_smi": q, "benchmark_gpu_index": self.gpu, "benchmark_gpu_uuid": self.gpu_uuid}

    def start(self, period=2.0):
        self._csv = open(os.path.join(self.out_dir, "gpu.csv"), "w")
        self._csv.write(self.GPU_FIELDS + "\n")
        self._csv.flush()
        self._smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={self.GPU_FIELDS}", "--format=csv,noheader,nounits",
                                      "-lms", "1000"], stdout=self._csv, stderr=subprocess.DEVNULL)
        super().start(period)

    def stop(self):
        super().stop()
        if self._smi:
            self._smi.terminate()
            self._smi.wait()
            self._csv.close()

    def sample(self):
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        procs = []
        for line in apps.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4 and p[1].isdigit():
                procs.append({"gpu_uuid": p[0], "pid": int(p[1]), "name": p[2], "mem_mib": p[3],
                              "ancestors": _ancestors(int(p[1]))})
        busy = subprocess.run(["ps", "-eo", "pid,ppid,pcpu,comm", "--sort=-pcpu"], capture_output=True, text=True).stdout
        cpu = []
        for line in busy.splitlines()[1:12]:
            p = line.split(None, 3)
            if len(p) == 4 and float(p[2]) > 20:
                cpu.append({"pid": int(p[0]), "pcpu": float(p[2]), "comm": p[3], "ancestors": _ancestors(int(p[0]))})
        return {"t": time.time(), "load": os.getloadavg(), "gpu_procs": procs, "cpu_busy": cpu}

    def _gpu_rows(self):
        rows = []
        with open(os.path.join(self.out_dir, "gpu.csv")) as f:
            for line in f.readlines()[1:]:
                p = [x.strip() for x in line.split(",")]
                try:
                    t = datetime.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                    rows.append({"t": t, "index": int(p[1]), "util": float(p[3]), "sm_mhz": float(p[5]),
                                 "temp_c": float(p[7]), "power_w": float(p[8]), "throttle": p[9]})
                except (ValueError, IndexError):
                    pass
        return rows

    def summary(self, spans, worker_pid):
        rows = [r for r in self._gpu_rows() if any(a <= r["t"] <= b for a, b in spans)]
        mine = [r for r in rows if r["index"] == self.gpu]
        others_busy = sorted({r["index"] for r in rows if r["index"] != self.gpu and r["util"] > 10})
        foreign_gpu, foreign_cpu = {}, {}
        for s in self.in_spans(spans):
            for p in s["gpu_procs"]:
                if p["gpu_uuid"] == self.gpu_uuid and worker_pid not in p["ancestors"]:
                    foreign_gpu[p["pid"]] = p["name"]
            for p in s["cpu_busy"]:
                if worker_pid not in p["ancestors"]:
                    foreign_cpu[p["pid"]] = p["comm"]
        mean = lambda k: round(sum(r[k] for r in mine) / len(mine), 1) if mine else None
        return {"samples": len(mine), "power_w_mean": mean("power_w"), "sm_mhz_mean": mean("sm_mhz"),
                "temp_c_min": min((r["temp_c"] for r in mine), default=None),
                "temp_c_max": max((r["temp_c"] for r in mine), default=None), "util_mean": mean("util"),
                "other_processes_on_gpu": foreign_gpu, "other_busy_cpu_processes": foreign_cpu,
                "other_gpus_busy": others_busy, "clean": not foreign_gpu}


class MacMonitor(Monitor):
    """macOS without root: load average, the thermal state (`pmset -g therm`), power source, and busy processes
    other than the worker. GPU use by other processes cannot be read without root (powermetrics)."""
    def meta(self):
        hw = subprocess.run(["system_profiler", "SPHardwareDataType", "SPDisplaysDataType"], capture_output=True,
                            text=True).stdout
        # the results are published: drop the machine's serial number and hardware identifiers
        hw = "\n".join(l for l in hw.splitlines() if not any(k in l for k in ("Serial", "UUID", "UDID")))
        return {"system_profiler": hw, "power_source": self._power()}

    @staticmethod
    def _power():
        return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip()

    def sample(self):
        therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout.strip()
        busy = subprocess.run(["ps", "-Ao", "pid,ppid,pcpu,comm", "-r"], capture_output=True, text=True).stdout
        cpu = []
        for line in busy.splitlines()[1:12]:
            p = line.split(None, 3)
            if len(p) == 4 and float(p[2]) > 20:
                cpu.append({"pid": int(p[0]), "ppid": int(p[1]), "pcpu": float(p[2]), "comm": p[3]})
        return {"t": time.time(), "load": os.getloadavg(), "therm": therm, "on_ac": "AC Power" in self._power(),
                "cpu_busy": cpu}

    def summary(self, spans, worker_pid):
        ss = self.in_spans(spans)
        foreign = {}
        for s in ss:
            for p in s["cpu_busy"]:
                if p["pid"] != worker_pid and p["ppid"] != worker_pid:
                    foreign[p["pid"]] = p["comm"]
        therm_notes = sorted({line.strip() for s in ss for line in s["therm"].splitlines() if "=" in line or "warning" in line.lower()})
        on_battery = any(not s["on_ac"] for s in ss)
        return {"samples": len(ss), "load_max": max((s["load"][0] for s in ss), default=None),
                "thermal_state": therm_notes, "on_battery": on_battery, "other_busy_cpu_processes": foreign,
                "clean": not foreign and not on_battery}


# ---------------------------------------------------------------------------------------------------- command line
def common_args(ap, trials_4096=1, warmup_4096=120.0):
    ap.add_argument("--tm2d-tree", default=None,
                    help="tm2d checkout to put first on sys.path (default: the environment's tm2d)")
    ap.add_argument("--trials-256", type=int, default=3, help="timed trials per 256^2 configuration (default 3)")
    ap.add_argument("--warmup-256", type=float, default=30.0, help="warm-up seconds at 256^2 (default 30)")
    if trials_4096:
        ap.add_argument("--trials-4096", type=int, default=trials_4096,
                        help=f"timed trials per 4096^2 configuration (default {trials_4096})")
        ap.add_argument("--warmup-4096", type=float, default=warmup_4096,
                        help=f"warm-up seconds at 4096^2 (default {warmup_4096:g})")
    ap.add_argument("--n-small", type=int, default=512, help="rotations of the short search (<= 1/4 of the search)")
    ap.add_argument("--max-rot", type=int, default=0,
                    help="rotations searched, extrapolated to the full grid (0 = full grid, the default; for quick "
                         "checks only)")
    ap.add_argument("--K", type=int, default=None, help="tm2d template_batch_size (default: 8, reduced by 1 until it fits)")
    ap.add_argument("--only", default=None, help="run only configurations whose name contains this text")
    ap.add_argument("--results-dir", default=None,
                    help="where results.json, log.txt and results.ipynb go (default: results_<machine>/)")
    ap.add_argument("--dry-run", action="store_true", help="print the configurations and exit")


def setup(a, sizes):
    """(groups, defaults, workers) from the parsed arguments."""
    groups = suite_groups(sizes)
    if a.only:
        groups = [[c for c in g if a.only in c["name"]] for g in groups]
        groups = [g for g in groups if g]
    per_size = lambda name: {size: getattr(a, f"{name}_{size}") for size in sizes}
    defaults = {"trials": per_size("trials"), "warmup_s": per_size("warmup"),
                "max_rotations": {size: a.max_rot for size in sizes}, "n_small": a.n_small, "K": a.K}
    workers = {"tm2d": {"python": sys.executable, "script": os.path.join(TESTS, "worker_tm2d.py"),
                        "probe": ["--probe"] + ([a.tm2d_tree] if a.tm2d_tree else [])}}
    return groups, defaults, workers


def full_protocol(ap, a):
    """True if the run used the standard protocol: every option at its default except the GPU / device choice."""
    keep = {"gpu", "device", "tm2d_tree", "results_dir", "dry_run"}
    return all(getattr(a, k) == ap.get_default(k) for k in vars(a) if k not in keep)


# ---------------------------------------------------------------------------------------------------- results
HOME = os.path.expanduser("~")


GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)


def scrub(x):
    """Replace the home directory with ~ in every string and remove GPU UUIDs (the results are published)."""
    if isinstance(x, str):
        return GPU_UUID.sub("GPU-<removed>", x.replace(HOME, "~"))
    if isinstance(x, dict):
        return {k: "<removed>" if isinstance(k, str) and k.endswith("uuid") and v else scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


def assemble(work_dir, results_dir, meta, configs, log):
    """results_<machine>/: results.json (metadata and every configuration's record), log.txt, results.ipynb."""
    os.makedirs(results_dir, exist_ok=True)
    records = []
    for c in configs:
        path = os.path.join(work_dir, c["name"] + ".json")
        if os.path.exists(path):
            with open(path) as f:
                records.append(json.load(f))
        else:
            records.append({"config": c, "ok": False, "error": "not run"})
    out = {"schema": 1, "machine": meta["machine"], "meta": meta,
           "work_dir": os.path.relpath(work_dir, ROOT), "configurations": records}
    with open(os.path.join(results_dir, "results.json"), "w") as f:
        json.dump(scrub(out), f, indent=1)
    with open(os.path.join(work_dir, "log.txt")) as f:
        log_text = f.read()
    with open(os.path.join(results_dir, "log.txt"), "w") as f:
        f.write(scrub(log_text))
    try:
        import notebook
        notebook.build(results_dir)
        log(f"notebook: {os.path.join(results_dir, 'results.ipynb')}")
    except Exception as e:     # the results are saved; the notebook can be rebuilt with tests/notebook.py
        log(f"notebook FAILED ({type(e).__name__}: {e}); rebuild with: python tests/notebook.py {results_dir}")


# ---------------------------------------------------------------------------------------------------- run
def run_suite(machine, groups, *, monitor, workers, defaults, tm2d_tree, vk_device, results_dir=None,
              full_protocol=True, extra_meta=None, dry_run=False):
    """machine: "M2" or "RTX". groups: list of lists of configs (see suite_groups). workers: {program: {"python": path,
    "script": path, "env": {...} (extra environment variables), "probe": [arguments printing a JSON version record]}}.
    defaults: settings added to every config; "trials", "warmup_s" and "max_rotations" are {image size: value}."""
    per_size = ("trials", "warmup_s", "max_rotations")
    configs = order_groups(groups)
    for c in configs:
        # a configuration's own K (K_OVERRIDE) stays unless --K was given
        c.update({k: v for k, v in defaults.items() if k not in per_size and not (k == "K" and v is None and "K" in c)})
        c.update({k: defaults[k][c["size"]] for k in per_size})
        c["vk_device"] = vk_device
        c["tm2d_tree"] = tm2d_tree
    if dry_run:
        for c in configs:
            print(json.dumps(c))
        return None
    results_dir = os.path.abspath(results_dir or os.path.join(ROOT, f"results_{machine}"))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    out_dir = os.path.join(WORK, f"{machine}_{socket.gethostname().split('.')[0]}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    monitor.out_dir = out_dir
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    ensure_data(configs, workers["tm2d"]["python"], vk_device, log=log)
    meta = {"machine": machine, "host": socket.gethostname().split(".")[0], "platform": platform.platform(),
            "started_at": now_iso(), "argv": sys.argv, "full_protocol": full_protocol, "defaults": defaults,
            "tm2d_tree": tm2d_tree, "vk_device": vk_device, "perf_test_git": git_info(ROOT), "monitor": monitor.meta()}
    for prog in sorted({c["program"] for c in configs}):
        w = workers[prog]
        meta[f"{prog}_env"] = run_json([w["python"], "-I", w["script"]] + w.get("probe", ["--probe"]),
                                       env={**os.environ, **w.get("env", {})})
    meta["simulations"] = {}            # seed, settings, software and SHA-256 of every dataset used
    for size, mol in sorted({(c["size"], c["molecule"]) for c in configs}):
        with open(os.path.join(DATA, f"sim_{size}_{mol}.json")) as f:
            meta["simulations"][f"sim_{size}_{mol}"] = {k: v for k, v in json.load(f).items() if k != "particles"}
    meta.update(extra_meta or {})
    meta["configs"] = [c["name"] for c in configs]
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    monitor.start()
    log(f"{machine}: {len(configs)} configurations -> {out_dir}"
        + ("" if full_protocol else " (NOT the standard protocol: options changed)"))
    rows = []
    try:
        for i, c in enumerate(configs):
            c["out"] = os.path.join(out_dir, c["name"] + ".json")
            cfg_path = os.path.join(out_dir, c["name"] + ".config.json")
            with open(cfg_path, "w") as f:
                json.dump(c, f, indent=1)
            w = workers[c["program"]]
            env = {**os.environ, **w.get("env", {})}
            log(f"[{i + 1}/{len(configs)}] {c['name']}")
            t0 = time.time()
            p = subprocess.Popen([w["python"], "-I", w["script"], cfg_path], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
            tail = []
            for line in p.stdout:
                if line.startswith("[") or "Error" in line or "Traceback" in line:
                    log("    " + line.rstrip())
                logf.write(line)
                tail = (tail + [line])[-40:]
            p.wait()
            complete = False
            if os.path.exists(c["out"]):
                with open(c["out"]) as f:
                    complete = "summary" in json.load(f)
            if not complete:
                rec = {"config": c, "ok": False, "error": f"exit {p.returncode}", "output_tail": "".join(tail)}
                with open(c["out"], "w") as f:
                    json.dump(rec, f, indent=1)
                log(f"    FAILED (exit {p.returncode}) after {time.time() - t0:.0f} s")
                rows.append((c["name"], None, None, None, "FAILED"))
                continue
            with open(c["out"]) as f:
                rec = json.load(f)
            if p.returncode != 0:     # crashed after writing its record (only optional outputs lost)
                rec["worker_exit_code"] = p.returncode
                log(f"    note: worker exited with {p.returncode} after writing its record")
            spans = [tuple(tr["spans"][k]) for tr in rec["timing"]["trials"] for k in ("short", "full")]
            rec["monitor"] = monitor.summary(spans, p.pid)
            rec["wall_s"] = time.time() - t0
            with open(c["out"], "w") as f:
                json.dump(rec, f, indent=1)
            s = rec["summary"]
            flags = ("" if rec["ok"] else " NOT ALL FOUND") + ("" if rec["monitor"]["clean"] else " INTERFERENCE")
            log(f"    matching {s['matching_time_s']:.2f} s{' (extrapolated)' if s['extrapolated'] else ''}, "
                f"{s['xcorr_per_s']:.0f} xcorr/s, total {s['total_time_s']:.2f} s; detection "
                f"{rec['detection']['found']}/{rec['detection']['particles']}{flags}; wall {time.time() - t0:.0f} s")
            rows.append((c["name"], s["matching_time_s"], s["xcorr_per_s"], s["total_time_s"], flags.strip() or "ok"))
    finally:
        monitor.stop()
        with open(os.path.join(out_dir, "summary.txt"), "w") as f:
            f.write(f"{'configuration':<48} {'matching (s)':>13} {'xcorr/s':>10} {'total (s)':>10}  status\n")
            fmt = lambda v, spec: "-" if v is None else format(v, spec)
            for name, T, r, tot, st in rows:
                f.write(f"{name:<48} {fmt(T, '.2f'):>13} {fmt(r, '.0f'):>10} {fmt(tot, '.2f'):>10}  {st}\n")
        meta["finished_at"] = now_iso()
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        log(f"done: {out_dir}/summary.txt")
        assemble(out_dir, results_dir, meta, configs, log)
    return out_dir
