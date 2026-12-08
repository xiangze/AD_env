"""Traffic constraints on a planned trajectory (C4; docs/c4_traffic_rules.md).

The source of truth is the map of the run (CARLA's map API in closed loop, nuScenes' stop_line
layer offline); providers turn it into the map-independent rules here. This package only does
geometry on the ego-frame plan and needs numpy alone (Python 3.8, runs in every container).
"""
from adenv.traffic.rules import (StopArea, apply_constraints, arc_length, first_stop,
                                 retime_plan, speed_cap)

__all__ = ["StopArea", "apply_constraints", "arc_length", "first_stop", "retime_plan", "speed_cap"]
