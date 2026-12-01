"""Decode RGB + uint16 depth from the Omen ZMQ publisher with timestamp skew gating."""

from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any

import cv2
import numpy as np
import zmq


def depth_png_b64(depth_u16: np.ndarray) -> str:
    z = np.asarray(depth_u16, dtype=np.uint16)
    ok, buf = cv2.imencode(".png", z)
    if not ok:
        raise RuntimeError("depth PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_depth_png_b64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    z = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if z is None:
        raise ValueError("failed to decode depth PNG")
    return np.asarray(z, dtype=np.uint16)


def clip_depth_mm(depth_u16: np.ndarray, min_mm: int = 70, max_mm: int = 500) -> np.ndarray:
    """Zero out out-of-range D405 readings (<70 mm blind zone or >500 mm background)."""
    z = np.asarray(depth_u16, dtype=np.uint16).copy()
    z[(z < min_mm) | (z > max_mm)] = 0
    return z


def depth_colormap_bgr(depth_u16: np.ndarray, max_mm: int = 2000) -> np.ndarray:
    z = np.asarray(depth_u16, dtype=np.float32)
    z[z <= 0] = np.nan
    scaled = np.nan_to_num(z, nan=0.0)
    scaled = np.clip(scaled, 0, max_mm)
    gray = (scaled * (255.0 / max(max_mm, 1))).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def parse_zmq_payload(data: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return RGB uint8 HxWx3 and depth uint16 HxW dicts keyed by camera name."""
    rgb: dict[str, np.ndarray] = {}
    depth: dict[str, np.ndarray] = {}
    for name, b64 in (data.get("images") or {}).items():
        raw = base64.b64decode(b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for name, b64 in (data.get("depths") or {}).items():
        depth[name] = decode_depth_png_b64(b64)
    return rgb, depth


class LatestZMQRGBD:
    """Background subscriber; keeps latest RGB JPEG bytes, depth uint16, and arrival timestamps."""

    def __init__(self, host: str, port: int = 5555) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._jpegs: dict[str, bytes] = {}
        self._depths: dict[str, np.ndarray] = {}
        self._rgb_recv_ms: dict[str, float] = {}
        self._depth_recv_ms: dict[str, float] = {}
        self._last_pub_ts_ms: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _now_ms() -> float:
        return time.monotonic() * 1000.0

    def _loop(self) -> None:
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.CONFLATE, True)
        sock.setsockopt(zmq.RCVTIMEO, 2000)
        sock.connect(f"tcp://{self.host}:{self.port}")
        while not self._stop.is_set():
            try:
                data = json.loads(sock.recv_string())
            except zmq.Again:
                continue
            except Exception:
                time.sleep(0.2)
                continue

            recv_ms = self._now_ms()
            pub_ts = data.get("ts_ms") or data.get("timestamp_ms")

            jpegs: dict[str, bytes] = {}
            for name, b64 in (data.get("images") or {}).items():
                try:
                    jpegs[name] = base64.b64decode(b64)
                except Exception:
                    continue

            depths: dict[str, np.ndarray] = {}
            for name, b64 in (data.get("depths") or {}).items():
                try:
                    depths[name] = decode_depth_png_b64(b64)
                except Exception:
                    continue

            if jpegs or depths:
                with self._lock:
                    if pub_ts is not None:
                        self._last_pub_ts_ms = float(pub_ts)
                    for k, v in jpegs.items():
                        self._jpegs[k] = v
                        self._rgb_recv_ms[k] = recv_ms
                    for k, v in depths.items():
                        self._depths[k] = v
                        self._depth_recv_ms[k] = recv_ms
        sock.close(0)

    def latest_depth(self, name: str, clip_range_mm: tuple[int, int] | None = None) -> np.ndarray | None:
        with self._lock:
            z = self._depths.get(name)
            if z is None:
                return None
            out = z.copy()
        if clip_range_mm is not None:
            out = clip_depth_mm(out, min_mm=clip_range_mm[0], max_mm=clip_range_mm[1])
        return out

    def latest_rgb(self, name: str) -> np.ndarray | None:
        """Decode latest JPEG for ``name`` to RGB uint8, or None."""
        with self._lock:
            jpeg = self._jpegs.get(name)
            if jpeg is None:
                return None
            raw = jpeg
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def latest_images(self) -> dict[str, np.ndarray]:
        with self._lock:
            names = list(self._jpegs.keys())
        out: dict[str, np.ndarray] = {}
        for name in names:
            rgb = self.latest_rgb(name)
            if rgb is not None:
                out[name] = rgb
        return out

    def latest_synced_bundle(
        self,
        rgb_keys: list[str],
        depth_keys: list[str] | None = None,
        ref_mono_ms: float | None = None,
        max_skew_ms: float = 25.0,
        max_age_ms: float = 40.0,
        clip_range_mm: tuple[int, int] | None = (70, 500),
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
        """Return (rgb_dict, depth_dict) only if all requested feeds are fresh and aligned.

        Returns None if any feed is missing, older than ``max_age_ms`` relative to
        ``ref_mono_ms`` (e.g., proprioception read timestamp), or skewed across cameras
        by more than ``max_skew_ms``.
        """
        depth_keys = depth_keys or []
        now_ms = self._now_ms() if ref_mono_ms is None else ref_mono_ms

        with self._lock:
            timestamps: list[float] = []
            raw_jpegs: dict[str, bytes] = {}
            raw_depths: dict[str, np.ndarray] = {}

            for k in rgb_keys:
                if k not in self._jpegs or k not in self._rgb_recv_ms:
                    return None
                ts = self._rgb_recv_ms[k]
                if abs(now_ms - ts) > max_age_ms:
                    return None
                timestamps.append(ts)
                raw_jpegs[k] = self._jpegs[k]

            for k in depth_keys:
                if k not in self._depths or k not in self._depth_recv_ms:
                    return None
                ts = self._depth_recv_ms[k]
                if abs(now_ms - ts) > max_age_ms:
                    return None
                timestamps.append(ts)
                raw_depths[k] = self._depths[k].copy()

            if len(timestamps) > 1 and (max(timestamps) - min(timestamps)) > max_skew_ms:
                return None

        rgb_out: dict[str, np.ndarray] = {}
        for k, raw in raw_jpegs.items():
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            rgb_out[k] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        depth_out: dict[str, np.ndarray] = {}
        for k, z in raw_depths.items():
            depth_out[k] = (
                clip_depth_mm(z, min_mm=clip_range_mm[0], max_mm=clip_range_mm[1])
                if clip_range_mm is not None
                else z
            )

        return rgb_out, depth_out

    def wait_for_depth(self, name: str, timeout_s: float = 15.0) -> np.ndarray:
        """Block until a depth frame for ``name`` arrives (or raise)."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            z = self.latest_depth(name)
            if z is not None:
                return z
            time.sleep(0.05)
        with self._lock:
            keys = sorted(self._depths.keys())
        raise RuntimeError(
            f"No depth frame for {name!r} within {timeout_s:.0f}s "
            f"(seen depth keys={keys}). On the Omen, restart without --no-depth "
            f"(normal: omen\\run_publish.bat) and confirm the dashboard wrist_depth feed is live."
        )

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
