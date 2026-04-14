"""
LEOSight Onboard Inference Engine
==================================
Simulates the satellite-side pipeline:

  ImageFrame -> Tiler -> CLIP Triage -> VLM -> Structured Text Insight
                                                    |
                                         ISL relay transmission queue

Timing models are calibrated to NVIDIA Jetson AGX Orin benchmarks.
Swap the mock inference calls for real torch/clip/llava calls on hardware.

Location: CosmicBeats-Simulator/leosight/leosight_onboard_engine.py
"""

import math
import json
import os
import time
import random
import hashlib
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Tuple
from datetime import datetime

# ── Dynamic base path (works on any machine) ─────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TASKS_DIR   = os.path.join(BASE_DIR, "tasks")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(TASKS_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Timing constants (Jetson AGX Orin benchmarks)
# ─────────────────────────────────────────────────────────────────────────────

CLIP_INFERENCE_MS      = 8.0     # CLIP ViT-B/32
VLM_INFERENCE_MS       = 4000.0  # LLaVA-1.5-7B INT4
CNN_TRIAGE_MS          = 2.0     # ResNet-18 scene classifier
ISL_TRANSMIT_MS_PER_KB = 0.8     # 10 Mbps ISL link


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SatelliteTile:
    tile_id:      str
    lat:          float
    lon:          float
    timestamp:    str
    sat_id:       str
    content_hash: str = ""

    def __post_init__(self):
        if not self.content_hash:
            seed = f"{self.lat:.2f}{self.lon:.2f}{self.timestamp}"
            self.content_hash = hashlib.md5(seed.encode()).hexdigest()[:8]


@dataclass
class TileEmbedding:
    tile_id:    str
    embedding:  List[float]
    cached:     bool  = False
    compute_ms: float = 0.0


@dataclass
class TriageResult:
    tile_id:         str
    relevant:        bool
    relevance_score: float
    method:          str       # "clip" | "cnn" | "cached"
    compute_ms:      float = 0.0


@dataclass
class VLMInsight:
    tile_id:     str
    lat:         float
    lon:         float
    sat_id:      str
    timestamp:   str
    event_type:  str
    severity:    int
    description: str
    confidence:  float
    compute_ms:  float = 0.0
    size_bytes:  int   = 0

    def to_relay_packet(self) -> dict:
        return {
            "leosight_insight": "v1",
            "tile":    self.tile_id,
            "lat":     self.lat,
            "lon":     self.lon,
            "sat":     self.sat_id,
            "t":       self.timestamp,
            "event":   self.event_type,
            "severity":self.severity,
            "desc":    self.description,
            "conf":    round(self.confidence, 3),
        }


@dataclass
class PassMetrics:
    sat_id:               str
    pass_duration_s:      float
    tiles_captured:       int
    tiles_triaged:        int
    tiles_vlm_processed:  int
    total_triage_ms:      float
    total_vlm_ms:         float
    total_transmit_ms:    float
    insights_generated:   int
    cache_hits:           int
    latency_tip_s:        float
    bandwidth_saved_x:    float


# ─────────────────────────────────────────────────────────────────────────────
# Embedding Cache (VLCache-style)
# ─────────────────────────────────────────────────────────────────────────────

class EmbeddingCache:
    def __init__(self, max_entries: int = 2000):
        self._cache: Dict[str, TileEmbedding] = {}
        self.max_entries = max_entries
        self.hits   = 0
        self.misses = 0

    def get(self, tile_id: str, content_hash: str) -> Optional[TileEmbedding]:
        key = f"{tile_id}:{content_hash}"
        if key in self._cache:
            self.hits += 1
            emb = self._cache[key]
            emb.cached = True
            return emb
        self.misses += 1
        return None

    def put(self, tile_id: str, content_hash: str, embedding: TileEmbedding):
        if len(self._cache) >= self.max_entries:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[f"{tile_id}:{content_hash}"] = embedding

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# CLIP Triage (simulated)
# ─────────────────────────────────────────────────────────────────────────────

class CLIPTriage:
    def __init__(self, cache: EmbeddingCache, threshold: float = 0.25):
        self.cache     = cache
        self.threshold = threshold

    def _mock_embedding(self, tile: SatelliteTile,
                        keywords: List[str]) -> Tuple[List[float], float]:
        rng = random.Random(tile.content_hash)
        emb = [rng.gauss(0, 1) for _ in range(512)]
        norm = math.sqrt(sum(x * x for x in emb))
        emb  = [x / norm for x in emb]
        base_score    = rng.uniform(0.05, 0.35)
        keyword_boost = 0.25 if rng.random() < 0.15 else 0.0
        return emb, min(1.0, base_score + keyword_boost)

    def triage(self, tile: SatelliteTile, keywords: List[str]) -> TriageResult:
        cached_emb = self.cache.get(tile.tile_id, tile.content_hash)
        if cached_emb is not None:
            _, score = self._mock_embedding(tile, keywords)
            return TriageResult(tile_id=tile.tile_id, relevant=score >= self.threshold,
                                relevance_score=score, method="cached",
                                compute_ms=CNN_TRIAGE_MS)

        emb, score = self._mock_embedding(tile, keywords)
        embedding_obj = TileEmbedding(tile_id=tile.tile_id, embedding=emb,
                                       cached=False, compute_ms=CLIP_INFERENCE_MS)
        self.cache.put(tile.tile_id, tile.content_hash, embedding_obj)
        return TriageResult(tile_id=tile.tile_id, relevant=score >= self.threshold,
                            relevance_score=score, method="clip",
                            compute_ms=CLIP_INFERENCE_MS)


# ─────────────────────────────────────────────────────────────────────────────
# VLM Inference Engine (simulated)
# ─────────────────────────────────────────────────────────────────────────────

_VLM_TEMPLATES = {
    "oil spill": [
        "Dark iridescent slick detected covering approximately {area:.1f} km2. "
        "Slick extends {dir} from source point at ({lat:.3f}, {lon:.3f}). "
        "Consistent with crude petroleum. Severity {sev}/5.",
        "No oil contamination detected. Ocean surface appears normal.",
    ],
    "wildfire": [
        "Active fire front detected with {area:.1f} km2 burn area. "
        "Smoke plume extending {dir}. Estimated spread rate {rate:.1f} km/h. Severity {sev}/5.",
        "Burn scar observed covering {area:.1f} km2. Fire appears contained. Severity {sev}/5.",
        "No fire activity detected in this tile.",
    ],
    "ship": [
        "{count} vessels detected. {type_desc}. Wake patterns suggest eastbound transit.",
        "No vessels detected in this tile.",
    ],
    "flood": [
        "Inundated area estimated {area:.1f} km2. "
        "Flooded agricultural fields and road segments visible. Severity {sev}/5.",
        "No flooding detected.",
    ],
    "default": [
        "No significant events detected.",
        "Partially cloud-covered. Analysis confidence reduced.",
    ],
}


class VLMInferenceEngine:
    def __init__(self, batch_size: int = 4, use_prefix_cache: bool = True):
        self.batch_size       = batch_size
        self.use_prefix_cache = use_prefix_cache
        self._prefix_cache: Dict[str, str] = {}
        self._infer_count = 0

    def infer(self, tile: SatelliteTile, prompt: str, event_type: str) -> VLMInsight:
        prefix     = prompt[:100]
        prefix_hit = self.use_prefix_cache and prefix in self._prefix_cache
        effective_ms = VLM_INFERENCE_MS * (0.6 if prefix_hit else 1.0)
        if not prefix_hit:
            self._prefix_cache[prefix] = "cached"
        self._infer_count += 1

        rng       = random.Random(tile.content_hash + str(self._infer_count))
        templates = _VLM_TEMPLATES.get(event_type, _VLM_TEMPLATES["default"])
        template  = rng.choice(templates)

        description = template.format(
            area      = rng.uniform(0.5, 50.0),
            dir       = rng.choice(["NE", "SW", "NW", "SE"]),
            lat       = tile.lat,
            lon       = tile.lon,
            sev       = rng.randint(1, 5),
            rate      = rng.uniform(0.5, 5.0),
            count     = rng.randint(1, 12),
            type_desc = rng.choice([
                "Mix of cargo and tanker vessels",
                "Fishing fleet (8 small vessels)",
                "Single large container ship",
            ]),
        )

        is_event   = "detected" in description.lower() and not description.lower().startswith("no ")
        severity   = rng.randint(1, 4) if is_event else 0
        confidence = rng.uniform(0.65, 0.95) if is_event else rng.uniform(0.85, 0.99)

        return VLMInsight(
            tile_id     = tile.tile_id,
            lat         = tile.lat,
            lon         = tile.lon,
            sat_id      = tile.sat_id,
            timestamp   = tile.timestamp,
            event_type  = event_type,
            severity    = severity,
            description = description,
            confidence  = confidence,
            compute_ms  = effective_ms,
            size_bytes  = len(description.encode()) + 200,
        )


# ─────────────────────────────────────────────────────────────────────────────
# ISL Relay Transmitter
# ─────────────────────────────────────────────────────────────────────────────

class ISLRelayTransmitter:
    ISL_BANDWIDTH_MBPS = 10.0

    def __init__(self):
        self._queue: List[dict] = []
        self._sent:  List[dict] = []

    def enqueue(self, insight: VLMInsight):
        self._queue.append(insight.to_relay_packet())

    def flush(self) -> Tuple[int, float, float]:
        total_bytes = sum(len(json.dumps(p).encode()) for p in self._queue)
        total_ms    = (total_bytes / (self.ISL_BANDWIDTH_MBPS * 1e6 / 8)) * 1000
        self._sent.extend(self._queue)
        n = len(self._queue)
        self._queue.clear()
        return n, total_bytes, total_ms

    @property
    def pending(self) -> int:
        return len(self._queue)

    @property
    def total_sent(self) -> int:
        return len(self._sent)


# ─────────────────────────────────────────────────────────────────────────────
# Onboard Inference Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class OnboardInferenceScheduler:
    def __init__(self, sat_id: str,
                 triage_threshold: float = 0.25,
                 vlm_batch_size: int = 4):
        self.sat_id  = sat_id
        self.cache   = EmbeddingCache()
        self.triage  = CLIPTriage(self.cache, triage_threshold)
        self.vlm     = VLMInferenceEngine(vlm_batch_size)
        self.isl     = ISLRelayTransmitter()
        self._active_tasks: Dict[str, dict] = {}

    def load_task(self, task_packet: str):
        task = json.loads(task_packet)
        self._active_tasks[task["task_id"]] = task
        print(f"[{self.sat_id}] Loaded task {task['task_id']} "
              f"({task['event_type']}, {task['tile_count']} tiles, "
              f"priority {task['priority']}/10)")

    def process_pass(self, captured_tiles: List[SatelliteTile],
                     power_budget_joules: float = 200.0) -> PassMetrics:
        if not self._active_tasks:
            print(f"[{self.sat_id}] No active tasks. Skipping pass.")
            return PassMetrics(self.sat_id, 0, len(captured_tiles), 0, 0, 0, 0, 0, 0, 0, 0, 0)

        task          = max(self._active_tasks.values(), key=lambda t: t["priority"])
        keywords      = task.get("triage_keywords", [])
        vlm_prompt    = task.get("vlm_prompt", "Describe this image.")
        event_type    = task.get("event_type", "default")
        task_tile_ids = {t["id"] for t in task.get("tiles", [])}

        TRIAGE_POWER_W = 8.0
        VLM_POWER_W    = 25.0
        remaining_J    = power_budget_joules

        triage_results: List[TriageResult]  = []
        relevant_tiles: List[SatelliteTile] = []
        total_triage_ms = 0.0
        first_insight_time_ms = None

        # Stage 1: Fast triage
        for tile in captured_tiles:
            if tile.tile_id not in task_tile_ids:
                continue
            energy_cost = TRIAGE_POWER_W * CNN_TRIAGE_MS / 1000.0
            if remaining_J < energy_cost:
                print(f"[{self.sat_id}] Power budget exhausted during triage.")
                break
            remaining_J -= energy_cost
            result = self.triage.triage(tile, keywords)
            triage_results.append(result)
            total_triage_ms += result.compute_ms
            if result.relevant:
                relevant_tiles.append(tile)

        # Stage 2: VLM inference
        vlm_insights: List[VLMInsight] = []
        total_vlm_ms = 0.0

        for tile in relevant_tiles:
            energy_cost = VLM_POWER_W * VLM_INFERENCE_MS / 1000.0
            if remaining_J < energy_cost:
                print(f"[{self.sat_id}] Power budget exhausted during VLM.")
                break
            remaining_J -= energy_cost
            insight = self.vlm.infer(tile, vlm_prompt, event_type)
            total_vlm_ms += insight.compute_ms
            vlm_insights.append(insight)
            if first_insight_time_ms is None:
                first_insight_time_ms = total_triage_ms + total_vlm_ms
            self.isl.enqueue(insight)

        n_sent, total_bytes, transmit_ms = self.isl.flush()

        latency_tip_s  = (first_insight_time_ms or 0) / 1000.0
        raw_image_bytes = len(captured_tiles) * 3_000_000
        bandwidth_saved = (raw_image_bytes / total_bytes) if total_bytes > 0 else 0

        metrics = PassMetrics(
            sat_id               = self.sat_id,
            pass_duration_s      = len(captured_tiles) * 2.0,
            tiles_captured       = len(captured_tiles),
            tiles_triaged        = len(triage_results),
            tiles_vlm_processed  = len(vlm_insights),
            total_triage_ms      = total_triage_ms,
            total_vlm_ms         = total_vlm_ms,
            total_transmit_ms    = transmit_ms,
            insights_generated   = n_sent,
            cache_hits           = self.cache.hits,
            latency_tip_s        = latency_tip_s,
            bandwidth_saved_x    = bandwidth_saved,
        )
        self._print_pass_summary(metrics, total_bytes)
        return metrics

    def _print_pass_summary(self, m: PassMetrics, bytes_sent: float):
        print(f"\n[{m.sat_id}] Pass Summary:")
        print(f"  Tiles captured        : {m.tiles_captured}")
        print(f"  Tiles in AOI+task     : {m.tiles_triaged}")
        print(f"  Relevant (post-triage): {m.tiles_vlm_processed}")
        print(f"  Insights generated    : {m.insights_generated}")
        print(f"  Triage time           : {m.total_triage_ms:.1f} ms")
        print(f"  VLM time              : {m.total_vlm_ms / 1000:.2f} s")
        print(f"  ISL transmit          : {m.total_transmit_ms:.2f} ms  "
              f"({bytes_sent / 1024:.1f} KB sent)")
        print(f"  Latency to tip        : {m.latency_tip_s:.2f} s  "
              f"(vs ~3600 s bent-pipe)")
        print(f"  Bandwidth savings     : {m.bandwidth_saved_x:.0f}x")
        print(f"  Cache hit rate        : {self.cache.hit_rate:.1%}")


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from leosight_ground_scheduler import LEOSightGroundScheduler

    scheduler = LEOSightGroundScheduler(["LEOSight-1", "LEOSight-2"])
    task      = scheduler.process_query("monitor the California coast for oil spills",
                                        duration_hours=6)
    uplink    = scheduler.export_uplink_packet(task)

    engine = OnboardInferenceScheduler("LEOSight-1")
    engine.load_task(uplink)

    now        = datetime.utcnow().isoformat() + "Z"
    sim_tiles  = [
        SatelliteTile(tile_id=t.tile_id, lat=t.lat, lon=t.lon,
                      timestamp=now, sat_id="LEOSight-1")
        for t in task.tiles[:50]
    ]
    engine.process_pass(sim_tiles, power_budget_joules=500.0)