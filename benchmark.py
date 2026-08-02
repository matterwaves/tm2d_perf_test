#!/usr/bin/env python3
"""Run run.py repeatedly and save its reported timings as JSON."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN_TIME_RE = re.compile(r"Run Time:\s*([0-9]+(?:\.[0-9]+)?)s")
TOTAL_TIME_RE = re.compile(r"Total Time:\s*([0-9]+(?:\.[0-9]+)?)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the TM2D test multiple times.")
    parser.add_argument("template_type", choices=("atomic", "density"))
    parser.add_argument("template_size", type=int)
    parser.add_argument("micrograph_size", type=int)
    parser.add_argument("micrograph_count", type=int)
    parser.add_argument("symmetry")
    parser.add_argument("defocus_count", type=int)
    parser.add_argument("output_radius", type=int)
    parser.add_argument("-n", "--trials", type=int, default=5)
    parser.add_argument("-c", "--cooldown", type=float, default=0.0,
                        help="seconds to wait between trials (default: 0)")
    parser.add_argument("-o", "--output", type=Path,
                        help="output JSON path (default: derived from parameters)")
    parser.add_argument("--run-script", type=Path,
                        default=Path(__file__).with_name("run.py"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.cooldown < 0:
        parser.error("--cooldown cannot be negative")
    return args


def default_output_path(parameters: dict, trials: int, cooldown: float) -> Path:
    parts = [str(value) for value in parameters.values()]
    parts.extend((f"T{trials}", f"C{cooldown:g}"))
    safe_parts = [re.sub(r"[^A-Za-z0-9.-]+", "_", part) for part in parts]
    return Path("_".join(safe_parts) + ".json")


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_trial(command: list[str], cwd: Path) -> tuple[float, float]:
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if process.wait() != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
    output = "".join(lines)
    run_match = RUN_TIME_RE.search(output)
    total_match = TOTAL_TIME_RE.search(output)
    if run_match is None or total_match is None:
        missing = []
        if run_match is None:
            missing.append("Run Time")
        if total_match is None:
            missing.append("Total Time")
        raise RuntimeError(f"run.py did not print: {', '.join(missing)}")
    return float(run_match.group(1)), float(total_match.group(1))


def main() -> int:
    args = parse_args()
    run_script = args.run_script.expanduser().resolve()
    if not run_script.is_file():
        raise FileNotFoundError(f"run script not found: {run_script}")
    parameters = {
        "template_type": args.template_type,
        "template_size": args.template_size,
        "micrograph_size": args.micrograph_size,
        "micrograph_count": args.micrograph_count,
        "symmetry": args.symmetry,
        "defocus_count": args.defocus_count,
        "output_radius": args.output_radius,
    }
    output_path = args.output or default_output_path(
        parameters, args.trials, args.cooldown
    )
    command = [sys.executable, str(run_script),
               *(str(value) for value in parameters.values())]
    data = {
        "parameters": parameters, "trials_requested": args.trials,
        "cooldown_seconds": args.cooldown,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "run_times_seconds": [],
        "total_times_seconds": [],
    }
    for index in range(args.trials):
        print(f"\n=== Trial {index + 1}/{args.trials} ===", flush=True)
        run_time, total_time = run_trial(command, run_script.parent)
        data["run_times_seconds"].append(run_time)
        data["total_times_seconds"].append(total_time)
        save_json(output_path, data)
        print(f"Recorded run={run_time:.6f} s, total={total_time:.6f} s "
              f"in {output_path}", flush=True)
        if index + 1 < args.trials and args.cooldown:
            print(f"Cooling down for {args.cooldown:g} s...", flush=True)
            time.sleep(args.cooldown)
    data["completed_at"] = datetime.now(timezone.utc).isoformat()
    save_json(output_path, data)
    print(f"\nCompleted {args.trials} trials. Results: {output_path}")
    # get average from last 5 trials
    if len(data["run_times_seconds"]) > 5:
        data["run_times_seconds"] = data["run_times_seconds"][-5:]
    if len(data["total_times_seconds"]) > 5:
        data["total_times_seconds"] = data["total_times_seconds"][-5:]
    average_run_time = sum(data["run_times_seconds"]) / len(data["run_times_seconds"])
    average_total_time = sum(data["total_times_seconds"]) / len(data["total_times_seconds"])
    if len(data["run_times_seconds"]) > 1:
        print(f"Average Run Time T: {average_run_time:.6f}s; "
              f"Stdev Run Time: {((sum((x - average_run_time) ** 2 for x in data['run_times_seconds']) / len(data['run_times_seconds'])) ** 0.5):.6f}s; "
              f"Average Total Time: {average_total_time:.6f}s "
              f"(from last {len(data['run_times_seconds'])} trials)")
    else:
        print(f"Average Run Time T: {average_run_time:.6f}s; "
                f"Average Total Time: {average_total_time:.6f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; completed trials remain in the JSON file.",
              file=sys.stderr)
        raise SystemExit(130)
