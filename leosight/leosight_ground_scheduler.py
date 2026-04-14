"""
LEOSight Ground Scheduler
=========================
Translates natural language queries into CosmicBeats-compatible task specifications.
Computes geographic AOI, tile grids along predicted ground tracks, and uplink schedules.

Location: CosmicBeats-Simulator/leosight/leosight_ground_scheduler.py
"""

import json
import math
import os
import re
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict
from datetime import datetime, timedelta

# ── Dynamic base path (works on any machine) ─────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
TASKS_DIR   = os.path.join(BASE_DIR, "tasks")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(TASKS_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GeoBounds:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.lat_min + self.lat_max) / 2,
                (self.lon_min + self.lon_max) / 2)

    def contains(self, lat: float, lon: float) -> bool:
        return (self.lat_min <= lat <= self.lat_max and
                self.lon_min <= lon <= self.lon_max)


@dataclass
class ImageTile:
    tile_id:  str
    lat:      float
    lon:      float
    size_km:  float = 10.0
    priority: float = 1.0


@dataclass
class TaskSpecification:
    task_id:                  str
    query:                    str
    event_type:               str
    bounds:                   GeoBounds
    tiles:                    List[ImageTile]
    priority:                 int
    created_at:               str
    valid_until:              str
    satellite_ids:            List[str] = field(default_factory=list)
    vlm_prompt:               str = ""
    triage_keywords:          List[str] = field(default_factory=list)
    estimated_tiles_per_pass: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bounds"] = asdict(self.bounds)
        d["tiles"]  = [asdict(t) for t in self.tiles]
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# Geographic region database  (center_lat, center_lon, radius_deg)
# ─────────────────────────────────────────────────────────────────────────────

REGION_DB: Dict[str, Tuple[float, float, float]] = {
    "california coast":  (36.8,  -121.9,  3.5),
    "gulf of mexico":    (25.0,   -90.0,  7.0),
    "great lakes":       (44.5,   -83.0,  4.0),
    "amazon":            (-3.5,   -60.0,  8.0),
    "mediterranean sea": (36.0,    18.0,  8.0),
    "sahara":            (23.0,    12.0, 12.0),
    "north sea":         (56.0,     4.0,  4.0),
    "south china sea":   (13.0,   115.0,  7.0),
    "yellow sea":        (35.0,   122.0,  4.0),
    "indian ocean":      (-10.0,   75.0, 10.0),
    "arctic":            (80.0,     0.0, 15.0),
    "antarctica":        (-80.0,    0.0, 15.0),
}

# Event keywords → (priority, VLM prompt, triage keywords)
EVENT_DB: Dict[str, Tuple[int, str, List[str]]] = {
    "oil spill": (
        8,
        "Analyze this satellite image for signs of oil spills or petroleum contamination. "
        "Describe the extent, color, and estimated area of any detected slicks. "
        "Rate severity 1-5.",
        ["dark sheen", "iridescent", "slick", "petroleum", "rainbow sheen"],
    ),
    "wildfire": (
        9,
        "Analyze this satellite image for active wildfires or burn scars. "
        "Identify smoke plumes, fire fronts, and burned area extent. "
        "Estimate progression direction and rate severity 1-5.",
        ["smoke", "fire", "burn", "charred", "flame", "pyrocumulus"],
    ),
    "flood": (
        8,
        "Analyze this satellite image for flooding or inundation. "
        "Identify flooded roads, buildings, and agricultural areas. "
        "Estimate flooded area in km2 and rate severity 1-5.",
        ["inundation", "flood", "water", "submerged", "overflow"],
    ),
    "ship": (
        5,
        "Detect and count vessels in this satellite image. "
        "Classify each vessel by type (cargo, tanker, fishing, military). "
        "Flag any vessels behaving anomalously.",
        ["vessel", "ship", "boat", "wake", "hull"],
    ),
    "deforestation": (
        6,
        "Identify deforestation or illegal logging activity in this image. "
        "Estimate cleared area and describe edge patterns. Rate severity 1-5.",
        ["clearing", "logging", "deforestation", "bare soil", "road cut"],
    ),
    "disaster": (
        9,
        "Assess this satellite image for natural disaster damage. "
        "Identify damaged structures, debris, and impacted infrastructure. "
        "Estimate affected area and severity 1-5.",
        ["damage", "rubble", "debris", "destroyed", "collapsed"],
    ),
    "default": (
        3,
        "Describe the key features visible in this satellite image. "
        "Note any anomalies or events of interest.",
        [],
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Query Parser
# ─────────────────────────────────────────────────────────────────────────────

class QueryParser:
    """Converts a natural language query into structured event + region params."""

    def parse(self, query: str) -> Tuple[str, Optional[GeoBounds], int, str, List[str]]:
        q = query.lower()

        # Detect event type
        event_type = "default"
        for key in EVENT_DB:
            if key in q:
                event_type = key
                break

        priority, vlm_prompt, triage_kws = EVENT_DB[event_type]

        # Detect region
        bounds = None
        for region_name, (clat, clon, radius) in REGION_DB.items():
            if region_name in q:
                bounds = GeoBounds(
                    lat_min=clat - radius,
                    lat_max=clat + radius,
                    lon_min=clon - radius,
                    lon_max=clon + radius,
                )
                break

        # Fallback: try to extract lat/lon coordinates from query text
        if bounds is None:
            coords = re.findall(
                r"(-?\d+\.?\d*)\s*°?\s*([NS]),?\s*(-?\d+\.?\d*)\s*°?\s*([EW])", q
            )
            if coords:
                lat = float(coords[0][0]) * (-1 if coords[0][1] == 's' else 1)
                lon = float(coords[0][2]) * (-1 if coords[0][3] == 'w' else 1)
                bounds = GeoBounds(lat - 2, lat + 2, lon - 2, lon + 2)

        # Last resort: global sweep
        if bounds is None:
            bounds = GeoBounds(-90, 90, -180, 180)

        return event_type, bounds, priority, vlm_prompt, triage_kws


# ─────────────────────────────────────────────────────────────────────────────
# Ground Track Calculator
# ─────────────────────────────────────────────────────────────────────────────

class GroundTrackCalculator:
    """
    Simplified LEO ground track propagation using a 2D circular orbit
    approximation. Sufficient for scheduling tiles without a full SGP4
    library. Replace with skyfield for production accuracy.
    """

    LEO_ALTITUDE_KM  = 550.0
    EARTH_RADIUS_KM  = 6371.0
    ORBITAL_PERIOD_S = 5760.0   # ~96 min
    TILE_SIZE_KM     = 10.0

    def __init__(self, inclination_deg: float = 97.5):
        self.inclination  = math.radians(inclination_deg)
        self.orbital_rate = 2 * math.pi / self.ORBITAL_PERIOD_S

    def position_at(self, t_seconds: float, raan_deg: float = 0.0) -> Tuple[float, float]:
        raan = math.radians(raan_deg)
        u    = self.orbital_rate * t_seconds

        x = (math.cos(raan) * math.cos(u) -
             math.sin(raan) * math.sin(u) * math.cos(self.inclination))
        y = (math.sin(raan) * math.cos(u) +
             math.cos(raan) * math.sin(u) * math.cos(self.inclination))
        z = math.sin(u) * math.sin(self.inclination)

        lat = math.degrees(math.asin(max(-1.0, min(1.0, z))))
        lon = math.degrees(math.atan2(y, x))
        lon = ((lon - math.degrees(7.292115e-5 * t_seconds) + 180) % 360) - 180

        return lat, lon

    def tiles_in_aoi(self, bounds: GeoBounds,
                     duration_s: float = 86400.0,
                     raan_deg: float = 0.0) -> List[ImageTile]:
        seen_ids = set()
        tiles: List[ImageTile] = []
        tile_deg = self.TILE_SIZE_KM / 111.0
        dt = 30.0
        t  = 0.0

        while t <= duration_s:
            lat, lon = self.position_at(t, raan_deg)
            if bounds.contains(lat, lon):
                grid_lat = round(lat / tile_deg) * tile_deg
                grid_lon = round(lon / tile_deg) * tile_deg
                tid = f"{grid_lat:.2f}_{grid_lon:.2f}"
                if tid not in seen_ids:
                    seen_ids.add(tid)
                    tiles.append(ImageTile(tile_id=tid, lat=grid_lat, lon=grid_lon,
                                           size_km=self.TILE_SIZE_KM))
            t += dt

        return tiles


# ─────────────────────────────────────────────────────────────────────────────
# Main Scheduler
# ─────────────────────────────────────────────────────────────────────────────

class LEOSightGroundScheduler:
    """
    Main ground scheduler for LEOSight.
    Translates NL queries -> TaskSpecification -> JSON uplink packet.
    """

    def __init__(self, satellite_ids: Optional[List[str]] = None):
        self.parser     = QueryParser()
        self.gt_calc    = GroundTrackCalculator()
        self.satellites = satellite_ids or ["SAT-001", "SAT-002", "SAT-003"]
        self._task_counter = 0

    def process_query(self, query: str,
                      duration_hours: float = 24.0,
                      satellite_raan_offsets: Optional[Dict[str, float]] = None
                      ) -> TaskSpecification:
        if satellite_raan_offsets is None:
            n = len(self.satellites)
            satellite_raan_offsets = {
                sid: (i * 360.0 / n)
                for i, sid in enumerate(self.satellites)
            }

        event_type, bounds, priority, vlm_prompt, triage_kws = self.parser.parse(query)

        duration_s = duration_hours * 3600.0
        all_tiles: List[ImageTile] = []
        seen_tile_ids = set()

        for sid in self.satellites:
            raan      = satellite_raan_offsets.get(sid, 0.0)
            sat_tiles = self.gt_calc.tiles_in_aoi(bounds, duration_s, raan)
            for tile in sat_tiles:
                if tile.tile_id not in seen_tile_ids:
                    tile.priority = priority / 10.0
                    all_tiles.append(tile)
                    seen_tile_ids.add(tile.tile_id)

        self._task_counter += 1
        now  = datetime.utcnow()
        task = TaskSpecification(
            task_id                  = f"LS-{now.strftime('%Y%m%d')}-{self._task_counter:04d}",
            query                    = query,
            event_type               = event_type,
            bounds                   = bounds,
            tiles                    = all_tiles,
            priority                 = priority,
            created_at               = now.isoformat() + "Z",
            valid_until              = (now + timedelta(hours=duration_hours)).isoformat() + "Z",
            satellite_ids            = list(self.satellites),
            vlm_prompt               = vlm_prompt,
            triage_keywords          = triage_kws,
            estimated_tiles_per_pass = max(1, len(all_tiles) // max(1, len(self.satellites))),
        )
        return task

    def export_uplink_packet(self, task: TaskSpecification,
                              output_path: Optional[str] = None) -> str:
        packet = {
            "leosight_uplink": "v1",
            "task_id":         task.task_id,
            "query":           task.query,
            "event_type":      task.event_type,
            "priority":        task.priority,
            "bounds": {
                "lat_min": task.bounds.lat_min,
                "lat_max": task.bounds.lat_max,
                "lon_min": task.bounds.lon_min,
                "lon_max": task.bounds.lon_max,
            },
            "vlm_prompt":      task.vlm_prompt,
            "triage_keywords": task.triage_keywords,
            "tile_count":      len(task.tiles),
            "tiles": [
                {"id": t.tile_id, "lat": t.lat, "lon": t.lon,
                 "size_km": t.size_km, "pri": t.priority}
                for t in task.tiles
            ],
            "valid_until":  task.valid_until,
            "satellites":   task.satellite_ids,
        }
        json_str = json.dumps(packet, indent=2)
        size_kb  = len(json_str.encode()) / 1024

        print(f"[Scheduler] Uplink packet: {task.task_id}")
        print(f"            Event:  {task.event_type}  Priority: {task.priority}/10")
        print(f"            Tiles:  {len(task.tiles)}")
        print(f"            Size:   {size_kb:.1f} KB  (ISL-transmissible)")

        if output_path is None:
            output_path = os.path.join(TASKS_DIR, f"{task.task_id}.json")

        with open(output_path, "w") as f:
            f.write(json_str)
        print(f"            Saved -> {output_path}")

        return json_str


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    scheduler = LEOSightGroundScheduler(
        satellite_ids=["LEOSight-1", "LEOSight-2", "LEOSight-3"]
    )

    queries = [
        "monitor the California coast for oil spills",
        "detect wildfires in the Amazon rainforest",
        "track ship movements in the South China Sea",
        "assess flood damage in the Gulf of Mexico",
    ]

    for q in queries:
        print("\n" + "=" * 60)
        print(f'Query: "{q}"')
        task = scheduler.process_query(q, duration_hours=24)
        scheduler.export_uplink_packet(task)
        print(f"  VLM prompt (first 100 chars): {task.vlm_prompt[:100]}...")