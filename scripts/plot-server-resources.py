#!/usr/bin/env python3
"""Plot an experiment directory produced by measure-server-resources.sh."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    output = Path(sys.argv[1])
    summary = json.loads((output / "summary.json").read_text())
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    origin = events[0]["time"]
    with (output / "samples.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if int(r["pid"]) == summary["inference_pid"]]
    with (output / "cpu-50ms.csv").open() as file:
        cpu = list(csv.DictReader(file))
    times = [float(r["monotonic_s"]) - origin for r in rows]
    rss = [float(r["rss_bytes"]) / 2**20 for r in rows]
    cpu_times = [(float(r["start_s"]) + float(r["end_s"])) / 2 - origin for r in cpu]
    cpu_usage = [float(r["cpu_percent_one_core"]) for r in cpu]
    prediction_events = [e for e in events if e["name"].startswith("prediction_")]
    first = prediction_events[0]["time"] - origin
    last = next(e["time"] - origin for e in events if e["name"] == f'idle_after_{len(prediction_events)}')
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), layout="constrained")
    for col in range(2):
        axes[0, col].plot(times, rss, color="#1667a8", linewidth=1)
        axes[1, col].plot(cpu_times, cpu_usage, color="#b45412", linewidth=1)
        axes[0, col].set_ylabel("Inference process RAM (RSS, MiB)")
        axes[1, col].set_ylabel("CPU % (100% = one logical core)")
        axes[1, col].set_xlabel("Seconds since startup began")
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
            for begin, end in zip(events, events[1:]):
                if begin["name"].startswith("prediction_"):
                    ax.axvspan(begin["time"] - origin, end["time"] - origin,
                               color="#267c55", alpha=.12)
            if col == 1:
                ax.set_xlim(first - .2, last + .8)
    axes[0, 0].set_title("Startup, 10 predictions, then 30 seconds idle")
    axes[0, 1].set_title("Prediction detail — green bands mark requests")
    axes[1, 1].set_ylim(0, max(v for t, v in zip(cpu_times, cpu_usage) if first <= t <= last) * 1.15)
    for index, event in enumerate(prediction_events, 1):
        axes[0, 1].text(event["time"] - origin, max(rss) + 6, str(index), fontsize=8)
    axes[0, 1].set_ylim(min(r for t, r in zip(times, rss) if t >= first) - 15, max(rss) + 35)
    fig.suptitle("Sample HEIC · production fast-v2.2 CUDA pipeline · 4 inference threads\n"
                 "RAM sampled ~1 ms; CPU in ~50 ms windows from 10 ms accounting ticks", fontsize=12)
    fig.savefig(output / "timeline.png", dpi=160)
    fig.savefig(output / "timeline.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
