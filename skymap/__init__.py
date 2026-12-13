"""
SkyMap — "Google Maps for drones".

A 3D city world model + multi-view synthetic renderer + 3D route planner +
mission simulator for delivery drones.

Modules
-------
classes    : detection class taxonomy (9 classes)
world      : procedural 3D city (buildings w/ heights, trees, power lines,
             rooftop clutter, pads, no-fly zones) + dynamic agents
             (people, vehicles, birds, other drones)
camera     : pinhole camera model (nadir + forward views)
render     : painter's-algorithm renderer with an object-ID buffer, giving
             occlusion-aware YOLO labels
occupancy  : 3D voxel occupancy map of the static world
planner    : 3D A* route planner with safety inflation + path smoothing
mission    : full delivery mission simulator (takeoff -> cruise -> deliver ->
             return), with live perception and replanning
"""

from .classes import CLASSES, CLASS_ID, NUM_CLASSES

__all__ = ["CLASSES", "CLASS_ID", "NUM_CLASSES"]
__version__ = "0.2.0"
