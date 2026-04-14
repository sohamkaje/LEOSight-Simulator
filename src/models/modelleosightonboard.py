"""
ModelLEOSightOnboard
====================
CosmicBeats Simulator model that integrates the LEOSight Onboard Inference
Engine into the simulation framework.

Location: CosmicBeats-Simulator/src/models/modelleosightonboard.py

After dropping this file in, add TWO lines to src/sim/modelinits.py:

    # At the top of modelinits.py, with the other imports:
    from src.models.modelleosightonboard import init_ModelLEOSightOnboard

    # Inside the modelInitDictionary dict:
    "ModelLEOSightOnboard": init_ModelLEOSightOnboard,
"""

import sys
import os
import json
from datetime import datetime
from typing import Optional

# ── CosmicBeats imports ───────────────────────────────────────────────────────
try:
    from src.models.imodel import IModel, EModelTag
    SIMULATOR_ENV = True
except ImportError:
    SIMULATOR_ENV = False
    EModelTag = None

    class IModel:
        """Stub so the file can be imported and tested outside the simulator."""
        iName                  = "ModelLEOSightOnboard"
        modelTag               = None
        ownerNode              = None
        supportedNodeClasses   = []
        dependencyModelClasses = []

        def __init__(self):
            self._modelArgs = {}

        def Execute(self):
            pass

        def call_APIs(self, _apiName, **_kwargs):
            pass

# ── LEOSight imports (leosight folder is a sibling of src) ───────────────────
_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))          # src/models/
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))         # CosmicBeats-Simulator/
_LEOSIGHT_DIR = os.path.join(_PROJECT_ROOT, "leosight")
if _LEOSIGHT_DIR not in sys.path:
    sys.path.insert(0, _LEOSIGHT_DIR)

from leosight.leosight_onboard_engine import (
    OnboardInferenceScheduler, SatelliteTile, PassMetrics
)


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

class ModelLEOSightOnboard(IModel):
    """
    CosmicBeats model that runs the LEOSight onboard inference pipeline.

    Config keys (in config JSON under this model):
        triage_threshold     float  default 0.25
        vlm_batch_size       int    default 4
        power_budget_joules  float  default 200.0
        isl_bandwidth_mbps   float  default 10.0

    APIs exposed to other models:
        receive_TaskPacket(_packet)  -> bool    uplink a JSON task spec
        get_PassMetrics()            -> PassMetrics | None
        get_InsightQueue()           -> list[dict]
        get_CacheStats()             -> dict
    """

    iName    = "ModelLEOSightOnboard"
    modelTag = EModelTag.COMPUTE if SIMULATOR_ENV else "COMPUTE"

    supportedNodeClasses   = ["SatBasic", "SatAdvanced", "SatLEOSight"]
    dependencyModelClasses = [
        ["ModelOrbit", "ModelOrbitOneFullUpdate", "ModelFixedOrbit"],
        ["ModelPower"],
        ["ModelImagingLogicBased"],
        ["ModelISL"],
    ]

    def __init__(self, _ownernodeins, _loggerins, _modelArgs):
        self.ownerNode  = _ownernodeins
        self._logger    = _loggerins
        self._modelArgs = _modelArgs

        sat_id     = str(getattr(_ownernodeins, "ID", "SAT-UNKNOWN"))
        threshold  = float(_modelArgs.get("triage_threshold",    0.25))
        batch_size = int(  _modelArgs.get("vlm_batch_size",       4))

        self._engine       = OnboardInferenceScheduler(sat_id, threshold, batch_size)
        self._power_budget = float(_modelArgs.get("power_budget_joules", 200.0))
        self._pending_tiles: list = []
        self._last_metrics: Optional[PassMetrics] = None
        self._epoch_count  = 0

        if _loggerins:
            _loggerins.info(f"[LEOSight] ModelLEOSightOnboard initialised on {sat_id}")

    # ── CosmicBeats interface ─────────────────────────────────────────────────

    def Execute(self):
        self._epoch_count += 1
        self._collect_new_images()

        PASS_INTERVAL_EPOCHS = 5760   # ~96 min at 1 s timestep
        if (self._epoch_count % PASS_INTERVAL_EPOCHS == 0
                and self._pending_tiles
                and self._engine._active_tasks):
            self._last_metrics  = self._engine.process_pass(
                self._pending_tiles, self._power_budget
            )
            self._pending_tiles = []
            self._relay_insights_via_isl()

    def call_APIs(self, _apiName: str, **_kwargs):
        handlers = {
            "receive_TaskPacket": self._api_receive_task,
            "get_PassMetrics":    self._api_get_metrics,
            "get_InsightQueue":   self._api_get_insights,
            "get_CacheStats":     self._api_cache_stats,
        }
        handler = handlers.get(_apiName)
        if handler:
            return handler(**_kwargs)
        raise ValueError(f"[LEOSight] Unknown API: {_apiName}")

    # ── API handlers ──────────────────────────────────────────────────────────

    def _api_receive_task(self, **kwargs):
        packet = kwargs.get("_packet", "")
        if packet:
            self._engine.load_task(packet)
            return True
        return False

    def _api_get_metrics(self, **kwargs):
        return self._last_metrics

    def _api_get_insights(self, **kwargs):
        return list(self._engine.isl._sent)

    def _api_cache_stats(self, **kwargs):
        return {
            "hit_rate": self._engine.cache.hit_rate,
            "hits":     self._engine.cache.hits,
            "misses":   self._engine.cache.misses,
            "size":     len(self._engine.cache._cache),
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _collect_new_images(self):
        if not SIMULATOR_ENV:
            return
        data_store = self.ownerNode.get_ModelByTag(EModelTag.DATASTORE)
        if data_store is None:
            return
        img = data_store.call_APIs("get_Data")
        while img is not None:
            tile = self._image_to_tile(img)
            if tile:
                self._pending_tiles.append(tile)
            img = data_store.call_APIs("get_Data")

    def _image_to_tile(self, img_obj) -> Optional[SatelliteTile]:
        try:
            orbit = self.ownerNode.get_ModelByTag(EModelTag.ORBITAL)
            pos   = orbit.call_APIs("get_Position",
                                    _time=getattr(img_obj, "timestamp", None))
            return SatelliteTile(
                tile_id   = f"{pos.lat:.2f}_{pos.lon:.2f}",
                lat       = float(pos.lat),
                lon       = float(pos.lon),
                timestamp = datetime.utcnow().isoformat() + "Z",
                sat_id    = str(self.ownerNode.ID),
            )
        except Exception as e:
            if self._logger:
                self._logger.warning(f"[LEOSight] Tile conversion error: {e}")
            return None

    def _relay_insights_via_isl(self):
        if not SIMULATOR_ENV:
            return
        isl_model = self.ownerNode.get_ModelByTag(EModelTag.ISL)
        if isl_model is None:
            return
        for insight_dict in self._engine.isl._sent[-20:]:
            isl_model.call_APIs("add_PacketToTransmit",
                                _packet=json.dumps(insight_dict).encode())


# ─────────────────────────────────────────────────────────────────────────────
# Factory function required by CosmicBeats modelinits.py
# ─────────────────────────────────────────────────────────────────────────────

def init_ModelLEOSightOnboard(_ownernodeins, _loggerins, _modelArgs):
    return ModelLEOSightOnboard(_ownernodeins, _loggerins, _modelArgs)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone test (run directly from src/models/)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running ModelLEOSightOnboard standalone test...")

    class MockNode:
        ID = "LEOSight-1"

    class MockLogger:
        def info(self, m):    print(f"INFO: {m}")
        def warning(self, m): print(f"WARN: {m}")

    model = ModelLEOSightOnboard(
        MockNode(), MockLogger(),
        {"triage_threshold": 0.25, "vlm_batch_size": 4, "power_budget_joules": 300.0}
    )

    from leosight.leosight_ground_scheduler import LEOSightGroundScheduler
    sched  = LEOSightGroundScheduler(["LEOSight-1"])
    task   = sched.process_query("detect wildfires in the Amazon rainforest")
    uplink = sched.export_uplink_packet(task)

    model.call_APIs("receive_TaskPacket", _packet=uplink)

    now = datetime.utcnow().isoformat() + "Z"
    model._pending_tiles = [
        SatelliteTile(t.tile_id, t.lat, t.lon, now, "LEOSight-1")
        for t in task.tiles[:30]
    ]
    model._engine.process_pass(model._pending_tiles, 500.0)
    print("\nCache stats:", model.call_APIs("get_CacheStats"))