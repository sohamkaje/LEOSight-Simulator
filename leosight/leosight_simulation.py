"""
LEOSight Trace-Driven Simulation
==================================
Evaluates end-to-end insight latency, bandwidth savings, and tip-and-cue
effectiveness across multiple monitoring workloads.

Corresponds to Weeks 7-8 of the evaluation plan.

Location: CosmicBeats-Simulator/leosight/leosight_simulation.py

Run from the leosight folder:
    python leosight_simulation.py

Or from the project root:
    python leosight/leosight_simulation.py
"""

import json
import os
import random
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import List

from leosight_ground_scheduler import LEOSightGroundScheduler
from leosight_onboard_engine   import (
    OnboardInferenceScheduler, SatelliteTile, PassMetrics
)

# ── Dynamic base path (works on any machine) ─────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TASKS_DIR   = os.path.join(BASE_DIR, "tasks")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(TASKS_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Baseline models for comparison
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BaselineMetrics:
    name:                 str
    latency_mean_s:       float
    latency_p95_s:        float
    tip_cue_success_rate: float


BASELINES = {
    "bent_pipe": BaselineMetrics(
        name                 = "Bent-Pipe (current SOTA)",
        latency_mean_s       = 3600.0,
        latency_p95_s        = 7200.0,
        tip_cue_success_rate = 0.08,
    ),
    "earthsight": BaselineMetrics(
        name                 = "EarthSight (onboard CNN)",
        latency_mean_s       = 360.0,
        latency_p95_s        = 900.0,
        tip_cue_success_rate = 0.45,
    ),
    "leosight": BaselineMetrics(
        name                 = "LEOSight (this work)",
        latency_mean_s       = 0.0,   # filled in by simulation
        latency_p95_s        = 0.0,
        tip_cue_success_rate = 0.0,
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Workloads
# ─────────────────────────────────────────────────────────────────────────────

WORKLOADS = [
    {"name": "Oil Spill Detection",
     "query": "monitor the California coast for oil spills",
     "hours": 24, "revisit_min": 90},

    {"name": "Wildfire Early Warning",
     "query": "detect wildfires in the Amazon rainforest",
     "hours": 12, "revisit_min": 60},

    {"name": "Maritime Surveillance",
     "query": "track ship movements in the South China Sea",
     "hours": 24, "revisit_min": 96},

    {"name": "Flood Assessment",
     "query": "assess flood damage in the Gulf of Mexico",
     "hours": 6, "revisit_min": 90},

    {"name": "Deforestation Monitoring",
     "query": "detect deforestation in the Amazon",
     "hours": 24, "revisit_min": 96},
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def simulate_passes(task, sat_id: str, n_passes: int = 8) -> List[List[SatelliteTile]]:
    """Simulate multiple satellite passes over the AOI."""
    if not task.tiles:
        return [[] for _ in range(n_passes)]

    rng    = random.Random(sat_id)
    passes = []
    for i in range(n_passes):
        tiles_per_pass = min(len(task.tiles), rng.randint(15, 40))
        pass_tiles     = rng.sample(task.tiles, tiles_per_pass)
        now = (datetime.utcnow() + timedelta(minutes=96 * i)).isoformat() + "Z"
        passes.append([
            SatelliteTile(tile_id=t.tile_id, lat=t.lat, lon=t.lon,
                          timestamp=now, sat_id=sat_id)
            for t in pass_tiles
        ])
    return passes


@dataclass
class WorkloadResult:
    workload:             str
    task_id:              str
    total_tiles:          int
    total_passes:         int
    total_insights:       int
    mean_latency_s:       float
    p95_latency_s:        float
    mean_bandwidth_kb:    float
    bandwidth_savings_x:  float
    cache_hit_rate:       float
    tip_cue_success_rate: float


# ─────────────────────────────────────────────────────────────────────────────
# Main simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation() -> List[WorkloadResult]:
    scheduler   = LEOSightGroundScheduler(["LEOSight-1", "LEOSight-2", "LEOSight-3"])
    all_results = []

    print("\n" + "=" * 70)
    print("  LEOSight Trace-Driven Simulation")
    print("=" * 70)

    for wl in WORKLOADS:
        print(f"\n> Workload: {wl['name']}")
        print(f'  Query: "{wl["query"]}"')

        task        = scheduler.process_query(wl["query"], duration_hours=wl["hours"])
        task_path   = os.path.join(TASKS_DIR, f"{task.task_id}.json")
        uplink      = scheduler.export_uplink_packet(task, output_path=task_path)

        all_latencies:    List[float] = []
        all_bandwidths:   List[float] = []
        total_insights    = 0
        total_cache_hits  = 0
        total_cache_total = 0

        for sat_id in ["LEOSight-1", "LEOSight-2", "LEOSight-3"]:
            engine = OnboardInferenceScheduler(sat_id, triage_threshold=0.25)
            engine.load_task(uplink)

            for pass_tiles in simulate_passes(task, sat_id, n_passes=8):
                metrics: PassMetrics = engine.process_pass(
                    pass_tiles, power_budget_joules=300.0
                )
                if metrics.insights_generated > 0:
                    all_latencies.append(metrics.latency_tip_s)
                    all_bandwidths.append(metrics.insights_generated * 0.5)
                    total_insights += metrics.insights_generated

            total_cache_hits  += engine.cache.hits
            total_cache_total += engine.cache.hits + engine.cache.misses

        mean_lat = sum(all_latencies) / len(all_latencies) if all_latencies else 0
        p95_lat  = sorted(all_latencies)[int(len(all_latencies) * 0.95)] if len(all_latencies) > 1 else mean_lat
        mean_bw  = sum(all_bandwidths) / len(all_bandwidths) if all_bandwidths else 0
        cache_hr = total_cache_hits / total_cache_total if total_cache_total > 0 else 0

        revisit_s   = wl["revisit_min"] * 60
        tip_success = (sum(1 for l in all_latencies if l < revisit_s) /
                       max(1, len(all_latencies)))
        bw_savings  = (3_000_000 / (mean_bw * 1024)) if mean_bw > 0 else 0

        result = WorkloadResult(
            workload             = wl["name"],
            task_id              = task.task_id,
            total_tiles          = len(task.tiles),
            total_passes         = 3 * 8,
            total_insights       = total_insights,
            mean_latency_s       = round(mean_lat, 2),
            p95_latency_s        = round(p95_lat,  2),
            mean_bandwidth_kb    = round(mean_bw,  2),
            bandwidth_savings_x  = round(bw_savings, 0),
            cache_hit_rate       = round(cache_hr, 3),
            tip_cue_success_rate = round(tip_success, 3),
        )
        all_results.append(result)

    return all_results


def print_comparison_table(results: List[WorkloadResult]):
    active = [r for r in results if r.total_insights > 0]
    if not active:
        print("\n  (No insights generated - check that AOI tiles are populated)")
        return

    ls_mean = sum(r.mean_latency_s for r in active) / len(active)
    ls_p95  = max(r.p95_latency_s  for r in active)
    ls_tip  = sum(r.tip_cue_success_rate for r in active) / len(active)
    ls_bw   = sum(r.bandwidth_savings_x  for r in active) / len(active)

    BASELINES["leosight"].latency_mean_s       = ls_mean
    BASELINES["leosight"].latency_p95_s        = ls_p95
    BASELINES["leosight"].tip_cue_success_rate = ls_tip

    print("\n" + "=" * 70)
    print("  RESULTS: LEOSight vs Baselines")
    print("=" * 70)
    col = 26
    print(f"{'System':<{col}} {'Mean Lat':>10} {'P95 Lat':>10} "
          f"{'BW Savings':>12} {'Tip&Cue':>9}")
    print("-" * 70)
    for key, b in BASELINES.items():
        bw = f"{ls_bw:.0f}x" if key == "leosight" else ("1x" if key == "bent_pipe" else "60x")
        print(f"{b.name:<{col}} {b.latency_mean_s:>9.0f}s {b.latency_p95_s:>9.0f}s "
              f"{bw:>12} {b.tip_cue_success_rate * 100:>8.0f}%")

    print(f"\n  Per-workload breakdown:")
    print(f"  {'Workload':<30} {'Insights':>9} {'Mean Lat':>10} "
          f"{'Cache HR':>10} {'Tip%':>8}")
    print("  " + "-" * 70)
    for r in results:
        print(f"  {r.workload:<30} {r.total_insights:>9} "
              f"{r.mean_latency_s:>10.2f}s {r.cache_hit_rate:>10.1%} "
              f"{r.tip_cue_success_rate:>8.1%}")


def save_results(results: List[WorkloadResult]):
    output = {
        "simulation_time": datetime.utcnow().isoformat() + "Z",
        "workloads":       [asdict(r) for r in results],
        "baselines":       {k: asdict(v) for k, v in BASELINES.items()},
    }
    path = os.path.join(RESULTS_DIR, "simulation_results.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved -> {path}")


if __name__ == "__main__":
    results = run_simulation()
    print_comparison_table(results)
    save_results(results)