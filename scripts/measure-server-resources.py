#!/usr/bin/env python3
"""Measure the real InferenceService in the production worker image.

Run with /app and the production model mounts, plus /sample.HEIC and a writable
/experiment mount. Does not access the database or the production photo store.
RAM is sampled externally to inference; CPU uses Linux process accounting ticks.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import time


def read_process(pid):
    base = Path(f"/proc/{pid}")
    stat = (base / "stat").read_text().rsplit(")", 1)[1].split()
    status = {}
    for line in (base / "status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:")):
            key, value, _ = line.split()
            status[key[:-1]] = int(value) * 1024
    return (int(stat[11]) + int(stat[12]), int(stat[17]), status)


def sample(root_pid, stop, ready, output, interval):
    sampler_started = time.monotonic()
    own_pid = os.getpid()
    targets = {root_pid}
    refreshed = 0
    with open(output, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["monotonic_s", "pid", "cpu_ticks", "threads", "rss_bytes",
                         "hwm_bytes", "anonymous_rss_bytes", "file_rss_bytes", "read_ms"])
        ready.set()
        while not stop.is_set():
            started = time.monotonic()
            if started - refreshed >= .005:
                pending = [root_pid]
                while pending:
                    pid = pending.pop()
                    try:
                        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    for child in map(int, children):
                        if child != own_pid and child not in targets:
                            targets.add(child)
                            pending.append(child)
                refreshed = started
            for pid in sorted(targets):
                try:
                    before = time.monotonic()
                    ticks, threads, status = read_process(pid)
                    after = time.monotonic()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                writer.writerow([(before + after) / 2, pid, ticks, threads,
                                 status.get("VmRSS", 0), status.get("VmHWM", 0),
                                 status.get("RssAnon", 0), status.get("RssFile", 0),
                                 (after - before) * 1000])
            stop.wait(max(0, interval - (time.monotonic() - started)))
    Path(output).with_name("sampler-stats.json").write_text(json.dumps({
        "wall_seconds": time.monotonic() - sampler_started,
        "cpu_seconds": time.process_time(),
        "final_process_counters": read_process(own_pid),
    }, indent=2) + "\n")


def summarize(output, events, child_pid):
    with (output / "samples.csv").open() as file:
        rows = [dict(row) for row in csv.DictReader(file) if int(row["pid"]) == child_pid]
    for row in rows:
        for key in row:
            row[key] = float(row[key])
    hz = os.sysconf("SC_CLK_TCK")
    phases = []
    windows = []
    for begin, end in zip(events, events[1:]):
        selected = [r for r in rows if begin["time"] <= r["monotonic_s"] < end["time"]]
        if len(selected) < 2:
            continue
        duration = end["time"] - begin["time"]
        cpu_seconds = (selected[-1]["cpu_ticks"] - selected[0]["cpu_ticks"]) / hz
        phase_windows = []
        anchor = selected[0]
        for row in selected[1:]:
            dt = row["monotonic_s"] - anchor["monotonic_s"]
            if dt >= .05:
                percent = 100 * (row["cpu_ticks"] - anchor["cpu_ticks"]) / hz / dt
                window = {"phase": begin["name"], "start_s": anchor["monotonic_s"],
                          "end_s": row["monotonic_s"], "cpu_percent_one_core": percent}
                phase_windows.append(percent)
                windows.append(window)
                anchor = row
        phases.append({"phase": begin["name"], "wall_seconds": duration,
                       "cpu_seconds_sampled": cpu_seconds,
                       "cpu_percent_one_core_mean": 100 * cpu_seconds / duration,
                       "cpu_percent_one_core_peak_50ms": max(phase_windows, default=None),
                       "rss_start_mib": selected[0]["rss_bytes"] / 2**20,
                       "rss_peak_mib": max(r["rss_bytes"] for r in selected) / 2**20,
                       "rss_end_mib": selected[-1]["rss_bytes"] / 2**20,
                       "kernel_hwm_mib": max(r["hwm_bytes"] for r in selected) / 2**20,
                       "samples": len(selected)})
    with (output / "cpu-50ms.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["phase", "start_s", "end_s", "cpu_percent_one_core"])
        writer.writeheader()
        writer.writerows(windows)
    gaps = [(b["monotonic_s"] - a["monotonic_s"]) * 1000 for a, b in zip(rows, rows[1:])]
    return {"inference_pid": child_pid, "cpu_accounting_hz": hz,
            "cpu_percent_definition": "100% = one logical CPU",
            "ram_sampling_ms": {"median": statistics.median(gaps),
                                "p99": sorted(gaps)[int(.99 * (len(gaps)-1))], "max": max(gaps)},
            "phases": phases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/experiment"))
    parser.add_argument("--photo", type=Path, default=Path("/sample.HEIC"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--interval-ms", type=float, default=1)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--final-idle-seconds", type=float, default=30)
    args = parser.parse_args()
    from backend.inference_service import InferenceService

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "events.jsonl").exists():
        raise RuntimeError("Choose a new output directory; existing measurements must not be overwritten")
    context = mp.get_context("spawn")
    stop, ready = context.Event(), context.Event()
    monitor = context.Process(target=sample, args=(os.getpid(), stop, ready,
                              output / "samples.csv", args.interval_ms / 1000))
    service = InferenceService("/models/regressor-fast-v2.2.onnx",
                               "/models/segformer-b0-step1-448.onnx", threads=4,
                               device=args.device)
    events, predictions = [], []

    def mark(name, **extra):
        event = {"name": name, "time": time.monotonic(), **extra}
        events.append(event)
        with (output / "events.jsonl").open("a") as file:
            file.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)

    monitor.start()
    if not ready.wait(10):
        raise RuntimeError("sampler did not become ready")
    try:
        mark("startup")
        service.start()
        child_pid = service.process.pid
        mark("ready_idle", inference_pid=child_pid)
        time.sleep(1)
        for index in range(1, args.repeats + 1):
            mark(f"prediction_{index}")
            state, result = service.predict(args.photo, output / f"model-input-{index}.jpg",
                                            output / f"diagnostics-{index}")
            predictions.append({"iteration": index, "state": state, "result": result})
            mark(f"idle_after_{index}", **predictions[-1])
            if state != "ok":
                raise RuntimeError(f"prediction {index} failed: {state}")
            time.sleep(args.final_idle_seconds if index == args.repeats else 1)
        mark("end")
        summary = {"photo_sha256": hashlib.sha256(args.photo.read_bytes()).hexdigest(),
                   "photo_bytes": args.photo.stat().st_size, "device_requested": args.device,
                   "threads": 4, "python": platform.python_version(),
                   "worker_image": os.environ.get("EXPERIMENT_WORKER_IMAGE"),
                   "logical_cpus_available": len(os.sched_getaffinity(0)),
                   "versions": {p: importlib.metadata.version(p) for p in
                                ("onnxruntime-gpu", "numpy", "numba", "pillow-heif", "opencv-python-headless")},
                   "source_sha256": {p: hashlib.sha256(Path("/app/backend", p).read_bytes()).hexdigest()
                                     for p in ("inference_service.py", "crop_selector.py")},
                   "model_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in Path("/models").glob("*.onnx")},
                   "predictions": predictions, "inference_pid": child_pid}
    finally:
        stop.set()
        monitor.join(10)
        if monitor.is_alive():
            monitor.terminate()
            monitor.join()
        service.stop()
    if monitor.exitcode != 0:
        raise RuntimeError(f"sampler failed: {monitor.exitcode}")
    summary.update(summarize(output, events, child_pid))
    summary["sampler"] = json.loads((output / "sampler-stats.json").read_text())
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
