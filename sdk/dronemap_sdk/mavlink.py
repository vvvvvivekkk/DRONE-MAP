"""
MAVLink bridge — publish detected safe-landing zones as LANDING_TARGET messages
to the flight controller (PX4, ArduPilot).

This is how a drone operator actually uses our perception on-board:

    from dronemap_sdk import EdgeDetector
    from dronemap_sdk.mavlink import LandingTargetPublisher

    det = EdgeDetector("/models/dronemap-v0.1.onnx")
    pub = LandingTargetPublisher("udpout:127.0.0.1:14550")

    while flying:
        frame_bytes = camera.capture_jpeg()
        dets, _, (w, h) = det.detect_bytes(frame_bytes)
        safe = [d for d in dets if d.cls.value == "safe_landing"]
        if not safe:
            continue
        best = max(safe, key=lambda d: d.confidence)
        pub.send(best.bbox, image_width=w, image_height=h,
                 altitude_m=telemetry.altitude_m, fov_degrees=70.0)

MAVLink spec: https://mavlink.io/en/messages/common.html#LANDING_TARGET
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("dronemap_sdk.mavlink")


@dataclass
class LandingTargetMsg:
    """Minimal shape of what we publish. Mirrors MAVLink LANDING_TARGET."""
    time_usec: int
    target_num: int
    frame: int              # MAV_FRAME_BODY_NED (8) or BODY_FRD (12)
    angle_x: float          # radians, pitch angle to target
    angle_y: float          # radians, yaw angle to target
    distance: float         # meters, straight-line to target
    size_x: float = 0.0     # radians, target angular size (optional)
    size_y: float = 0.0
    position_valid: int = 0  # 0 = angle-based, 1 = position-based
    type: int = 0            # MAV_LANDING_TARGET_TYPE_VISION_OTHER


class LandingTargetPublisher:
    """
    Publishes LANDING_TARGET messages at up to `max_hz` to a MAVLink endpoint.

    `endpoint` examples:
        - `udpout:127.0.0.1:14550`     (PX4 SITL default)
        - `udpout:192.168.1.10:14550`  (companion -> flight controller)
        - `serial:/dev/ttyAMA0:921600` (UART on Jetson Orin -> Pixhawk)
    """

    MAV_FRAME_BODY_FRD = 12
    LANDING_TARGET_TYPE_VISION = 2

    def __init__(
        self,
        endpoint: str,
        system_id: int = 1,
        component_id: int = 196,
        max_hz: float = 10.0,
        target_num: int = 0,
    ):
        try:
            from pymavlink import mavutil
        except ImportError as e:
            raise RuntimeError(
                "pymavlink not installed. `pip install pymavlink` on the drone."
            ) from e

        self._mav = mavutil.mavlink_connection(
            endpoint,
            source_system=system_id,
            source_component=component_id,
        )
        self._min_interval = 1.0 / max_hz if max_hz > 0 else 0.0
        self._last_sent: float = 0.0
        self._target_num = target_num
        logger.info("MAVLink publisher ready: endpoint=%s sysid=%d compid=%d",
                    endpoint, system_id, component_id)

    # -----------------------------------------------------------------
    def send(
        self,
        bbox,                       # BBox or similar with x_center, y_center, width, height (normalized)
        image_width: int,
        image_height: int,
        altitude_m: float,
        fov_degrees: float = 70.0,
    ) -> Optional[LandingTargetMsg]:
        """
        Convert a normalized bbox + camera intrinsics into angular offsets
        and publish LANDING_TARGET.

        Returns the message sent, or None if rate-limited.
        """
        now = time.monotonic()
        if now - self._last_sent < self._min_interval:
            return None
        self._last_sent = now

        # Normalize center to [-1, 1] about image center.
        dx = (bbox.x_center - 0.5) * 2.0
        dy = (bbox.y_center - 0.5) * 2.0

        # Angular offsets. Horizontal FOV = fov_degrees; vertical scaled by aspect ratio.
        aspect = image_width / max(image_height, 1)
        fov_h_rad = math.radians(fov_degrees)
        fov_v_rad = fov_h_rad / aspect

        angle_x = dy * (fov_v_rad / 2.0)    # pitch
        angle_y = dx * (fov_h_rad / 2.0)    # yaw

        # Straight-line distance = altitude / cos(angle)  (approximate)
        distance = altitude_m / max(math.cos(math.hypot(angle_x, angle_y)), 0.1)

        size_x = bbox.width  * fov_h_rad
        size_y = bbox.height * fov_v_rad

        msg = LandingTargetMsg(
            time_usec=int(time.time() * 1e6),
            target_num=self._target_num,
            frame=self.MAV_FRAME_BODY_FRD,
            angle_x=angle_x,
            angle_y=angle_y,
            distance=distance,
            size_x=size_x,
            size_y=size_y,
            position_valid=0,
            type=self.LANDING_TARGET_TYPE_VISION,
        )

        self._mav.mav.landing_target_send(
            msg.time_usec,
            msg.target_num,
            msg.frame,
            msg.angle_x,
            msg.angle_y,
            msg.distance,
            msg.size_x,
            msg.size_y,
        )
        logger.debug("LANDING_TARGET sent: angle_x=%.3f angle_y=%.3f dist=%.1f",
                     angle_x, angle_y, distance)
        return msg

    def close(self) -> None:
        try:
            self._mav.close()
        except Exception:
            pass
