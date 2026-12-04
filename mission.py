#!/usr/bin/env python3
"""
RoboVerse 2026 Qualifier (University category)

fixed route through the space port, at two altitudes:
- Pass 1  LOW_ALT_M   - looks for yellow barrels (always on the ground)
- Pass 2  HIGH_ALT_M  - same route reversed, looks for red barrels (elevated)

While flying, every RGB frame (throttled) goes to the YOLO Detector. Each detection
is turned into an estimated world position so the same barrel is only counted once.
Depth-based avoidance (AvoidancePlanner) is a safety layer on top of the route.

Reference modules used:
    drone_control.Drone                     - MAVSDK offboard control
    get_position_with_task.SharedState      - latest NED position / yaw
    get_position_with_task.position_monitor_task
    Detector.Detector                       - threaded YOLO (best.pt / best.onnx)
    depth_receiver.DepthReceiver            - /depth_camera frames
    AvoidancePlanner.AvoidancePlanner       - depth clearance + sidestep target

Run:   python3 qualifier_mission.py
Stop:  Ctrl+C once  (the drone lands, then the summary is written)

Output (SAVE_DIR, default /tmp/detections):
    det_*.jpg        annotated frames with detections
    detections.log   one line per raw YOLO detection
    barrels.csv      de-duplicated barrels
    summary.json     counts + eligibility

Frame convention (matches the qualifier PDF map):
    origin = spawn point (crosshair, bottom-left of the map)
    north  = towards the top of the map, east = towards the right
    1 map grid = 4 m; the drone spawns facing east (map right)
"""

import asyncio
import csv
import json
import math
import os
import signal
import subprocess
import threading
import time

import cv2
import numpy as np
from gz.msgs10.image_pb2 import Image
from gz.transport13 import Node

from AvoidancePlanner import AvoidancePlanner
from Detector import Detector
from depth_receiver import DepthReceiver
from drone_control import Drone
from get_position_with_task import SharedState, position_monitor_task


# ================================================
# CONFIG
# ==========================================

# --- Topics / model ------------------------------
# Topic (model x500_depth_0, sensor IMX214)
RGB_TOPIC = "/world/roboverse/model/x500_depth_0/link/camera_link/sensor/IMX214/image"
DEPTH_TOPIC = "/depth_camera"
MODEL_PATH = "best.pt"            # or "best.onnx"; classes: yellow_barrel, red_barrel
CONF_THRESHOLD = 0.6
DETECT_DEVICE = "cpu"
FRAME_SKIP = 10                   # send every Nth camera frame to YOLO
SAVE_DIR = "/tmp/detections"     # open with: xdg-open /tmp/detections/
CLEAR_OLD_IMAGES = True          # delete det_*.jpg from previous runs at start
OPEN_FOLDER_AT_END = True        # run xdg-open on SAVE_DIR after landing

YELLOW_CLASS = "yellow_barrel"
RED_CLASS = "red_barrel"

SHOW_WINDOW = False               # live detection window (needs OpenCV with GUI)
AUTO_FIND_RGB_TOPIC = True 

# Cameras 
# Depth intrinsics from the reference code (640x480, fx=fy=433).
DEPTH_K = np.array([[433.0, 0.0, 320.0],
                    [0.0, 433.0, 240.0],
                    [0.0, 0.0, 1.0]])
DEPTH_W, DEPTH_H = 640, 480
# RGB horizontal field of view. CHECK this against the IMX214 sensor in the
# model SDF (<horizontal_fov> in radians -> degrees). Only affects position
# estimates used for de-duplication, not detection itself.
RGB_HFOV_DEG = 73.0
BARREL_HEIGHT_M = 1.2             # used for range only when depth is unavailable

# Flight
LOW_ALT_M = 1.5                   # pass 1 (yellow, ground level)
HIGH_ALT_M = 4.5                  # pass 2 (red, elevated up to ~6 m)
DO_HIGH_PASS = True
LOOKAHEAD_M = 2.0                 # carrot distance; larger = faster (~1 m/s per m)
WP_TOLERANCE_M = 0.7
ALT_TOLERANCE_M = 0.4
YAW_ALIGN_DEG = 30.0              # turn on the spot first if heading error > this
SETPOINT_HZ = 20.0
CONTROL_HZ = 10.0
STUCK_TIMEOUT_S = 6.0             # skip a waypoint if no progress for this long
SCAN_STEP_DEG = 60.0
SCAN_DWELL_S = 0.6

# Obstacle avoidance (depth)
AVOID_TRIGGER_M = 2.0             # react if something is closer than this ahead
CRITICAL_M = 0.8                  # back off if closer than this
AVOID_STEP_M = 1.0
DEPTH_ROW_BAND = (0.38, 0.62)     # rows of the depth image used (near the horizon).

FLOOR_IGNORE_M = 0.3             # depth points lower than this (floor) are ignored
MIN_VALID_DEPTH_M = 0.3          # closer readings are treated as invalid
CLEARANCE_PCT = 10               # percentile of depth used as "distance ahead"

# Barrel 
DEDUP_RADIUS_M = 3.0              # same-colour detections closer than this = same barrel
CONFIRM_HITS = 2                  # frames needed before a barrel is counted

EXPECTED_YELLOW = None
EXPECTED_RED = None

# Timing
MISSION_TIME_LIMIT_S = 9 * 60 + 15   # land before the 10-minute window closes

# Route
# (north_m, east_m, yaw_scan). Drawn from the PDF map, origin at the spawn
# crosshair. yaw_scan=True -> rotate 360 deg on the spot to look around.
ROUTE = [
    (0.0, 0.0, False),     # 0  spawn
    (16.0, 0.5, False),    # 1  room A, west lane north
    (16.0, 8.5, False),    # 2
    (8.0, 8.5, True),      # 3  room A middle, between the crates - scan
    (1.0, 8.5, False),     # 4
    (1.0, 16.0, False),    # 5
    (12.0, 16.0, False),   # 6  room A east lane -> doorway to lower corridor
    (12.0, 28.0, False),   # 7  lower corridor east
    (15.2, 28.0, False),   # 8  right room SW
    (15.2, 36.5, False),   # 9  right room SE
    (20.6, 36.5, False),   # 10 right room NE
    (20.6, 32.3, True),    # 11 right room, north of crate - scan
    (28.2, 32.3, False),   # 12 up the right corridor to the top corridor
    (28.2, 20.1, False),   # 13 top corridor west to the north arm
    (36.2, 20.1, False),   # 14 north arm
    (36.2, 16.1, False),   # 15 jog west
    (40.5, 16.1, True),    # 16 north dead end - scan
    (36.2, 16.1, False),   # 17 back out
    (36.2, 20.1, False),   # 18
    (28.2, 20.1, False),   # 19
    (28.2, 3.5, False),    # 20 top corridor, west end
    (28.2, 8.0, False),    # 21
    (19.0, 8.0, False),    # 22 left corridor down into room A
]


# =============================================================================
# Helpers
# =============================================================================

def opencv_has_gui():
    """False for opencv-python-headless (cv2.namedWindow would crash)."""
    for line in cv2.getBuildInformation().splitlines():
        if line.strip().startswith("GUI:"):
            return "NONE" not in line.upper()
    return True


def wrap_deg(a):
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


class MissionTimeUp(Exception):
    pass


class MissionAbort(Exception):
    pass


class _CountingModel:
    """Wraps the YOLO model inside Detector to count inferences and boxes."""

    def __init__(self, model, stats):
        self._model = model
        self._stats = stats

    def __call__(self, *args, **kwargs):
        results = self._model(*args, **kwargs)
        self._stats["yolo"] += 1
        try:
            self._stats["boxes"] += sum(len(r.boxes) for r in results if r.boxes is not None)
        except Exception:
            pass
        return results

    def __getattr__(self, name):
        return getattr(self._model, name)


class BarrelRegistry:
    """Thread-safe list of barrels; merges repeated detections of the same barrel."""

    def __init__(self, t0, save_dir):
        self.t0 = t0
        self.save_dir = save_dir
        self.lock = threading.Lock()
        self.barrels = []          # dicts
        self.first_time = {}       # class -> seconds when first confirmed

    def observe(self, cls, conf, pos, image_path):
        """pos = (north, east, up, range) or None."""
        if pos is None:
            return
        n, e, up, rng = pos
        w = 1.0 / max(rng, 1.0)    # trust close detections more
        with self.lock:
            best, best_d = None, DEDUP_RADIUS_M
            for b in self.barrels:
                if b["class"] != cls:
                    continue
                d = math.hypot(b["north"] - n, b["east"] - e)
                if d < best_d:
                    best, best_d = b, d
            if best is None:
                best = {"id": len(self.barrels) + 1, "class": cls, "north": n, "east": e,
                        "up": up, "w": 0.0, "hits": 0, "max_conf": 0.0,
                        "confirmed": False, "t_confirmed": None, "image": image_path}
                self.barrels.append(best)
            tot = best["w"] + w
            best["north"] = (best["north"] * best["w"] + n * w) / tot
            best["east"] = (best["east"] * best["w"] + e * w) / tot
            best["up"] = (best["up"] * best["w"] + up * w) / tot
            best["w"] = tot
            best["hits"] += 1
            if conf > best["max_conf"]:
                best["max_conf"] = conf
                best["image"] = image_path
            if not best["confirmed"] and best["hits"] >= CONFIRM_HITS:
                best["confirmed"] = True
                t = time.time() - self.t0
                best["t_confirmed"] = round(t, 1)
                self.first_time.setdefault(cls, t)
                count = sum(1 for b in self.barrels if b["class"] == cls and b["confirmed"])
                print(f"\n*** NEW {cls.upper()} #{count} at N={best['north']:.1f} "
                      f"E={best['east']:.1f} up={best['up']:.1f}m  "
                      f"(t={t:.0f}s, conf={best['max_conf']:.2f}) ***\n")

    def count(self, cls):
        with self.lock:
            return sum(1 for b in self.barrels if b["class"] == cls and b["confirmed"])

    def all_found(self):
        if EXPECTED_YELLOW is None or EXPECTED_RED is None:
            return False
        return self.count(YELLOW_CLASS) >= EXPECTED_YELLOW and self.count(RED_CLASS) >= EXPECTED_RED

    def save(self):
        with self.lock:
            rows = [b for b in self.barrels if b["confirmed"]]
        os.makedirs(self.save_dir, exist_ok=True)
        path = os.path.join(self.save_dir, "barrels.csv")
        with open(path, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["id", "class", "north_m", "east_m", "up_m", "hits", "max_conf",
                         "t_confirmed_s", "image"])
            for b in rows:
                wr.writerow([b["id"], b["class"], f"{b['north']:.2f}", f"{b['east']:.2f}",
                             f"{b['up']:.2f}", b["hits"], f"{b['max_conf']:.2f}",
                             b["t_confirmed"], b["image"]])
        return path, rows


def estimate_barrel_position(bbox, img_w, img_h, depth, pose):
    """Return (north, east, up, range) of a detection, or None if pose unknown."""
    if pose is None:
        return None
    x1, y1, x2, y2 = bbox
    u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    f = (img_w / 2.0) / math.tan(math.radians(RGB_HFOV_DEG) / 2.0)
    tan_b = (u - img_w / 2.0) / f          # right of centre = positive
    tan_el = (img_h / 2.0 - v) / f         # above centre = positive

    rng = None
    if depth is not None:
        dh, dw = depth.shape
        sx, sy = dw / img_w, dh / img_h
        bw, bh = (x2 - x1) * 0.25, (y2 - y1) * 0.25   # central half of the box
        c0, c1 = int(max(0, (u - bw) * sx)), int(min(dw, (u + bw) * sx + 1))
        r0, r1 = int(max(0, (v - bh) * sy)), int(min(dh, (v + bh) * sy + 1))
        patch = depth[r0:r1, c0:c1]
        vals = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 30.0)]
        if vals.size >= 5:
            rng = float(np.percentile(vals, 30))
    if rng is None:
        rng = f * BARREL_HEIGHT_M / max(y2 - y1, 1.0)

    yaw = math.radians(pose["yaw_deg"])
    fwd, right = rng, rng * tan_b
    north = pose["north"] + fwd * math.cos(yaw) - right * math.sin(yaw)
    east = pose["east"] + fwd * math.sin(yaw) + right * math.cos(yaw)
    up = -pose["down"] + rng * tan_el
    return north, east, up, rng


# =============================================================================
# Mission
# =============================================================================

class QualifierMission:
    def __init__(self):
        self.t0 = time.time()
        self.drone = Drone()
        self.state = SharedState()
        self.stop_event = asyncio.Event()
        self.registry = BarrelRegistry(self.t0, SAVE_DIR)
        self.stats = {"rgb": 0, "submitted": 0, "yolo": 0, "boxes": 0, "logged": 0}
        self.abort = False

        os.makedirs(SAVE_DIR, exist_ok=True)
        if CLEAR_OLD_IMAGES:
            for f in os.listdir(SAVE_DIR):
                if f.startswith("det_") and f.endswith(".jpg"):
                    os.remove(os.path.join(SAVE_DIR, f))
        self.log_lock = threading.Lock()
        self.log_path = os.path.join(SAVE_DIR, "detections.log")
        self.log_file = open(self.log_path, "w", buffering=1)   # line-buffered
        self.log_file.write(f"# RoboVerse qualifier run started {time.ctime(self.t0)}\n")

        self.depth_rx = DepthReceiver(DEPTH_TOPIC)
        self.planner = AvoidancePlanner(K=DEPTH_K, width=DEPTH_W, height=DEPTH_H,
                                        safe_distance=AVOID_TRIGGER_M,
                                        critical_distance=CRITICAL_M)

        self.detector = Detector(model_path=MODEL_PATH,
                                 confidence_threshold=CONF_THRESHOLD,
                                 callback=self._on_detection,
                                 num_workers=1,
                                 device=DETECT_DEVICE,
                                 save_dir=SAVE_DIR,
                                 enable_display=self._display_ok(),
                                 display_window_name="RoboVerse Qualifier - Detections")
        self.detector.model = _CountingModel(self.detector.model, self.stats)
        names = dict(self.detector.model.names)
        print(f"Model {MODEL_PATH} classes: {names}")
        for c in (YELLOW_CLASS, RED_CLASS):
            if c not in names.values():
                print(f"!! Class '{c}' is not in the model - fix YELLOW_CLASS/RED_CLASS")
        self.rgb_node = None

        self.target = None          # (north, east, down, yaw_deg) streamed to PX4
        self._stream_task = None
        self._monitor_task = None
        self.airborne = False

    @staticmethod
    def _display_ok():
        if not SHOW_WINDOW:
            return False
        if opencv_has_gui():
            return True
        print("!! OpenCV was installed without GUI support (opencv-python-headless).")
        print("!! Detection still works and images are saved; the live window is off.")
        print("!! To get the window:  pip uninstall -y opencv-python-headless && "
              "pip install --force-reinstall opencv-python")
        return False

    # pose
    def pose(self):
        p, y = self.state.latest_position, self.state.latest_yaw
        if p is None or y is None:
            return None
        return {"north": p.north_m, "east": p.east_m, "down": p.down_m,
                "yaw_deg": y, "yaw": math.radians(y)}

    def elapsed(self):
        return time.time() - self.t0

    def check_time(self):
        if self.abort:
            raise MissionAbort()
        if self.elapsed() > MISSION_TIME_LIMIT_S:
            raise MissionTimeUp()

    def _request_abort(self):
        if self.abort:
            print("\nAlready stopping - please wait for landing")
            return
        print("\n!! Ctrl+C - stopping and landing")
        self.abort = True

    # vision
    def _rgb_callback(self, msg: Image):
        """Gazebo -> Detector, same approach as CameraBridge in mission.py:
        every FRAME_SKIP-th frame is converted RGB->BGR and submitted.
        Pose and depth are attached so detections can be placed on the map."""
        try:
            self.stats["rgb"] += 1
            if self.stats["rgb"] % FRAME_SKIP != 0:
                return
            if self.detector.queue.qsize() >= 2:      # YOLO busy: drop, stay real-time
                return
            ch = msg.step // msg.width if msg.step else 3
            frame = np.frombuffer(msg.data, dtype=np.uint8)
            if ch == 3:
                frame = frame.reshape((msg.height, msg.width, 3))
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            else:                                     # padded rows / RGBA
                frame = frame.reshape((msg.height, -1))[:, :msg.width * ch]
                frame = frame.reshape((msg.height, msg.width, ch))
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR if ch == 4 else cv2.COLOR_RGB2BGR)
            if self.stats["submitted"] == 0:
                print(f"First RGB frame: {msg.width}x{msg.height}, {ch} channels")
            self.stats["submitted"] += 1
            self.detector.submit_image(bgr, context={
                "t": time.time(),
                "pose": self.pose(),                 # pose when the frame was taken
                "depth": self.depth_rx.get_frame(),  # matching depth for ranging
            })
        except Exception as e:
            print(f"[camera] Frame error: {e}")

    def _on_detection(self, detections, annotated_image, context):
        """Runs in the Detector worker thread."""
        h, w = annotated_image.shape[:2]
        for d in detections:
            pose = context.get("pose")
            pos = estimate_barrel_position(d["bbox"], w, h, context.get("depth"), pose)
            self._log_detection(d, pos, pose, context.get("saved_path"), context.get("t"))
            self.registry.observe(d["class_name"], d["confidence"], pos,
                                  context.get("saved_path"))

    def _log_detection(self, d, pos, pose, image_path, t_frame):
        t = (t_frame or time.time()) - self.t0
        x1, y1, x2, y2 = (int(v) for v in d["bbox"])
        line = f"t={t:6.1f}s  {d['class_name']:<14} conf={d['confidence']:.2f}  bbox=[{x1},{y1},{x2},{y2}]"
        if pos is not None:
            line += f"  barrel N={pos[0]:6.1f} E={pos[1]:6.1f} up={pos[2]:4.1f} range={pos[3]:4.1f}"
        if pose is not None:
            line += (f"  drone N={pose['north']:6.1f} E={pose['east']:6.1f} "
                     f"alt={-pose['down']:4.1f} yaw={pose['yaw_deg']:6.1f}")
        line += f"  img={os.path.basename(image_path or '-')}"
        with self.log_lock:
            self.stats["logged"] += 1
            self.log_file.write(line + "\n")
        print("  [det] " + line)

    def start_vision(self):
        self.rgb_node = Node()
        self.rgb_topic = RGB_TOPIC
        if self.rgb_node.subscribe(Image, RGB_TOPIC, self._rgb_callback):
            print(f"Subscribed to RGB: {RGB_TOPIC}")
        else:
            print(f"!! Failed to subscribe to {RGB_TOPIC}")

    @staticmethod
    def _is_depth_sensor(topic):
        """True for depth-image topics. Looks at the sensor name only, so a model
        called x500_depth_0 with an RGB sensor (IMX214) is NOT excluded."""
        sensor = topic.split("/sensor/", 1)[1] if "/sensor/" in topic else topic
        return "depth" in sensor.lower()

    async def _frames_arrive(self, timeout):
        start_count, start = self.stats["rgb"], time.time()
        while time.time() - start < timeout:
            if self.stats["rgb"] > start_count:
                return True
            await asyncio.sleep(0.2)
        return False

    async def check_camera(self, timeout=5.0):
        """Make sure RGB frames arrive; if not, look for the right image topic."""
        if await self._frames_arrive(timeout):
            print(f"RGB frames OK on {self.rgb_topic}")
            return
        print(f"\n!! NO RGB FRAMES on {RGB_TOPIC}")

        try:
            topics = list(self.rgb_node.topic_list())
        except Exception as e:
            topics = []
            print(f"!! Could not list gz topics ({e})")
        image_topics = [t for t in topics if t.endswith("/image") or "camera" in t.lower()]
        print("Image-like topics found:")
        for t in image_topics:
            print("    " + t)

        if AUTO_FIND_RGB_TOPIC:
            candidates = [t for t in image_topics
                          if t not in (DEPTH_TOPIC, RGB_TOPIC) and not self._is_depth_sensor(t)]
            candidates.sort(key=lambda t: ("x500_vision" not in t, not t.endswith("/image")))
            for t in candidates:
                try:
                    self.rgb_node.unsubscribe(self.rgb_topic)
                except Exception:
                    pass
                if not self.rgb_node.subscribe(Image, t, self._rgb_callback):
                    continue
                self.rgb_topic = t
                print(f"Trying {t} ...")
                if await self._frames_arrive(3.0):
                    print(f"RGB frames OK on {t}  ->  set RGB_TOPIC to this in the config")
                    return

        print("!! Detection cannot work. Find the camera with:  gz topic -l | grep image")
        print("!! then check it with:  gz topic -e -t <topic> -n 1 | head")
        print("!! Continuing the flight anyway.\n")

    # setpoint streaming 
    async def _stream_setpoints(self):
        """Keep sending the current target so PX4 never drops out of offboard."""
        warned = False
        while not self.stop_event.is_set():
            if self.target is not None:
                n, e, d, y = self.target
                try:
                    await self.drone.send_position_setpoint(n, e, d, y)
                except Exception as ex:
                    if not warned:
                        print(f"[Setpoint] {ex}")
                        warned = True
            await asyncio.sleep(1.0 / SETPOINT_HZ)

    # takeoff / land
    async def wait_for_pose(self, timeout=30.0):
        start = time.time()
        while self.pose() is None:
            if time.time() - start > timeout:
                raise RuntimeError("No local position from PX4 (is vision odometry running?)")
            await asyncio.sleep(0.2)

    async def wait_until_armable(self, timeout=30.0):
        start = time.time()
        async for h in self.drone.drone.telemetry.health():
            if h.is_armable and h.is_local_position_ok:
                return
            if time.time() - start > timeout:
                print("!! Health checks not all OK - trying to arm anyway")
                return

    async def takeoff(self, alt):
        await self.wait_until_armable()
        p = self.pose()
        yaw0 = p["yaw_deg"]
        self.target = (p["north"], p["east"], p["down"], yaw0)
        self._stream_task = asyncio.create_task(self._stream_setpoints())
        await asyncio.sleep(0.5)                       # PX4 needs setpoints first

        print("Arming")
        await self.drone.drone.action.arm()
        print("Starting offboard")
        await self.drone.drone.offboard.start()
        self.airborne = True

        print(f"Climbing to {alt:.1f} m")
        self.target = (p["north"], p["east"], -alt, yaw0)
        await self.wait_altitude(alt, timeout=15.0)

    async def wait_altitude(self, alt, timeout=15.0):
        start = time.time()
        while time.time() - start < timeout:
            self.check_time()
            p = self.pose()
            if p and abs(-p["down"] - alt) < ALT_TOLERANCE_M:
                return
            await asyncio.sleep(0.1)
        print(f"!! Altitude {alt:.1f} m not reached in {timeout:.0f}s, continuing")

    async def change_altitude(self, alt):
        n, e, _, y = self.target
        self.target = (n, e, -alt, y)
        await self.wait_altitude(alt)

    async def land(self):
        print("Landing")
        self.stop_event.set()
        if self._stream_task:
            await asyncio.gather(self._stream_task, return_exceptions=True)
        try:
            await self.drone.land()        # offboard.stop -> land -> disarm
        except Exception as e:
            print(f"Land warning: {e}")

    # navigation
    def _depth_obstacles(self, pose):
        """Depth image with invalid pixels and the floor pushed far away (100 m)."""
        depth = self.depth_rx.get_frame()
        if depth is None:
            return None
        h = depth.shape[0]
        r0, r1 = int(h * DEPTH_ROW_BAND[0]), int(h * DEPTH_ROW_BAND[1])
        d = depth[r0:r1, :].astype(np.float32)
        d[~np.isfinite(d) | (d < MIN_VALID_DEPTH_M)] = 100.0
        fy, cy = DEPTH_K[1, 1] * h / DEPTH_H, DEPTH_K[1, 2] * h / DEPTH_H
        rows = np.arange(r0, r1, dtype=np.float32)[:, None]
        height = -pose["down"] - d * (rows - cy) / fy     # height above ground of each pixel
        d[height < FLOOR_IGNORE_M] = 100.0
        return d

    def _avoid(self, pose, dist_to_wp, carrot):
        """Adjust the carrot if the depth camera sees something before the waypoint."""
        d = self._depth_obstacles(pose)
        if d is None:
            return carrot, None
        w = d.shape[1]
        left, center, right = (float(np.percentile(d[:, a:b], CLEARANCE_PCT))
                               for a, b in ((0, w // 3), (w // 3, 2 * w // 3), (2 * w // 3, w)))
        if not (center < AVOID_TRIGGER_M and center < dist_to_wp - 0.3):
            return carrot, None

        yaw = pose["yaw"]
        if center < CRITICAL_M:                   # too close: back off
            n = pose["north"] - 0.7 * math.cos(yaw)
            e = pose["east"] - 0.7 * math.sin(yaw)
            return (n, e), f"BACK  C={center:.1f}"

        # Planner picks the most open direction; sidestep that way (keep facing
        # the waypoint) until the path ahead clears.
        hist, angles, _ = self.planner.compute_histogram(d)
        angle, _ = self.planner.select_direction(hist, angles)
        side = 1.0 if angle >= 0 else -1.0       # +1 = right of the camera
        fwd, lat = 0.2, side * AVOID_STEP_M
        n = pose["north"] + fwd * math.cos(yaw) - lat * math.sin(yaw)
        e = pose["east"] + fwd * math.sin(yaw) + lat * math.cos(yaw)
        return (n, e), f"AVOID {'R' if side > 0 else 'L'}  L={left:.1f} C={center:.1f} R={right:.1f}"

    async def goto(self, wn, we, alt, label):
        down = -alt
        best = float("inf")
        last_progress = time.time()
        last_print = 0.0
        while True:
            self.check_time()
            p = self.pose()
            dn, de = wn - p["north"], we - p["east"]
            dist = math.hypot(dn, de)

            if dist < WP_TOLERANCE_M and abs(p["down"] - down) < ALT_TOLERANCE_M + 0.3:
                return True
            if dist < best - 0.3:
                best, last_progress = dist, time.time()
            elif time.time() - last_progress > STUCK_TIMEOUT_S:
                print(f"!! Stuck going to {label} ({dist:.1f} m away) - skipping")
                return False

            want_yaw = math.degrees(math.atan2(de, dn)) if dist > 1.0 else self.target[3]
            yaw_err = wrap_deg(want_yaw - p["yaw_deg"])
            note = ""
            if abs(yaw_err) > YAW_ALIGN_DEG:
                # turn on the spot so the cameras look where we are going
                n, e = self.target[0], self.target[1]
                last_progress = time.time()
                note = "TURN"
            else:
                step = min(LOOKAHEAD_M, dist)
                n = p["north"] + step * dn / dist
                e = p["east"] + step * de / dist
                (n, e), note = self._avoid(p, dist, (n, e))
                note = note or ""
            self.target = (n, e, down, want_yaw)

            if time.time() - last_print > 1.0:
                last_print = time.time()
                print(f"[{self.elapsed():5.0f}s] -> {label}  dist={dist:4.1f}  "
                      f"N={p['north']:5.1f} E={p['east']:5.1f} alt={-p['down']:.1f}  "
                      f"Y={self.registry.count(YELLOW_CLASS)} R={self.registry.count(RED_CLASS)}  "
                      f"rgb={self.stats['rgb']} yolo={self.stats['yolo']} "
                      f"boxes={self.stats['boxes']}  {note}")
            await asyncio.sleep(1.0 / CONTROL_HZ)

    async def yaw_scan(self, alt):
        n, e, _, yaw = self.target
        steps = int(round(360.0 / SCAN_STEP_DEG))
        for k in range(1, steps + 1):
            self.check_time()
            y = wrap_deg(yaw + k * SCAN_STEP_DEG)
            self.target = (n, e, -alt, y)
            start = time.time()
            while time.time() - start < 3.0:
                p = self.pose()
                if abs(wrap_deg(y - p["yaw_deg"])) < 10.0:
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(SCAN_DWELL_S)

    def save_depth_debug(self, name="depth_debug.png"):
        """Save what the depth camera sees, with the rows used for avoidance marked."""
        depth = self.depth_rx.get_frame()
        if depth is None:
            print("!! No depth frames on " + DEPTH_TOPIC)
            return
        d = depth.astype(np.float32).copy()
        d[~np.isfinite(d)] = 15.0
        img = cv2.applyColorMap((np.clip(d, 0, 15) / 15 * 255).astype(np.uint8), cv2.COLORMAP_JET)
        h = d.shape[0]
        for f in DEPTH_ROW_BAND:
            cv2.line(img, (0, int(h * f)), (d.shape[1], int(h * f)), (255, 255, 255), 2)
        cv2.imwrite(os.path.join(SAVE_DIR, name), img)
        thirds = [d[i * h // 3:(i + 1) * h // 3] for i in range(3)]
        print("Depth check (closest 10% in top / middle / bottom of image): " +
              " / ".join(f"{np.percentile(t, 10):.1f} m" for t in thirds) +
              f"  -> {os.path.join(SAVE_DIR, name)}")

    async def fly_route(self, route, alt, name):
        print(f"\n===== {name}: {len(route)} waypoints at {alt:.1f} m =====")
        for i, (n, e, scan) in enumerate(route):
            if self.registry.all_found():
                print("All expected barrels found - ending route early")
                return
            label = f"{name} WP{i}"
            await self.goto(n, e, alt, label)
            if scan:
                await self.yaw_scan(alt)

    # ---------------- main ---------------------------------
    async def run(self):
        print("Connecting to PX4 ...")
        # mavsdk_server is started during connect(). Ignoring SIGINT while it starts
        # means it inherits "ignore", so Ctrl+C no longer kills it before we land.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        await self.drone.connect()
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, self._request_abort)
        self._monitor_task = asyncio.create_task(
            position_monitor_task(self.drone, self.state, self.stop_event))
        await self.wait_for_pose()
        self.start_vision()
        await self.check_camera()

        try:
            await self.takeoff(LOW_ALT_M)
            self.save_depth_debug()
            await self.fly_route(ROUTE, LOW_ALT_M, "LOW pass")
            if DO_HIGH_PASS and not self.registry.all_found():
                print(f"Climbing to {HIGH_ALT_M:.1f} m for the HIGH pass")
                await self.change_altitude(HIGH_ALT_M)
                await self.fly_route(list(reversed(ROUTE)), HIGH_ALT_M, "HIGH pass")
            print("Route complete")
        except MissionTimeUp:
            print("!! Time limit reached")
        except MissionAbort:
            print("!! Stopped by user")
        except asyncio.CancelledError:
            print("!! Cancelled")
        except Exception as e:
            print(f"!! Mission error: {type(e).__name__}: {e}")
        finally:
            if self.airborne:
                await self.land()
            self.stop_event.set()
            if self._monitor_task:
                self._monitor_task.cancel()
                await asyncio.gather(self._monitor_task, return_exceptions=True)
            self.report()
            self.detector.stop()
            self.log_file.close()
            if OPEN_FOLDER_AT_END:
                try:
                    subprocess.Popen(["xdg-open", os.path.abspath(SAVE_DIR)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass

    def report(self):
        path, rows = self.registry.save()
        y = [b for b in rows if b["class"] == YELLOW_CLASS]
        r = [b for b in rows if b["class"] == RED_CLASS]
        print("\n================ QUALIFIER SUMMARY ================")
        print(f"Run time: {self.elapsed():.0f} s")
        for b in rows:
            print(f"  #{b['id']:<2} {b['class']:<14} N={b['north']:6.1f} E={b['east']:6.1f} "
                  f"up={b['up']:4.1f}  t={b['t_confirmed']}s  conf={b['max_conf']:.2f}")
        print(f"Yellow: {len(y)}  Red: {len(r)}  "
              f"(estimated points {50 * len(y) + 100 * len(r)}, before time bonus)")
        ok = len(y) >= 1 and len(r) >= 1
        print("University eligibility (>=1 yellow AND >=1 red): " + ("YES" if ok else "NO"))
        print(f"Frames: rgb={self.stats['rgb']} sent_to_yolo={self.stats['submitted']} "
              f"inferred={self.stats['yolo']} boxes={self.stats['boxes']} "
              f"logged={self.stats['logged']}")
        if self.stats["rgb"] == 0:
            print("!! No camera frames were received - check RGB_TOPIC")
        elif self.stats["yolo"] == 0:
            print("!! Frames arrived but YOLO never ran - check the Detector/model load")
        elif self.stats["boxes"] == 0:
            print(f"!! YOLO ran {self.stats['yolo']} times but found nothing above conf "
                  f"{CONF_THRESHOLD} - try lowering CONF_THRESHOLD or check where the barrels were")
        print(f"Barrel log: {path}\nDetection log: {self.log_path}\nImages: {os.path.abspath(SAVE_DIR)}")
        with open(os.path.join(SAVE_DIR, "summary.json"), "w") as f:
            json.dump({"run_time_s": round(self.elapsed(), 1), "yellow": len(y), "red": len(r),
                       "eligible_university": ok,
                       "barrels": [{k: b[k] for k in ("id", "class", "north", "east", "up",
                                                      "hits", "max_conf", "t_confirmed", "image")}
                                   for b in rows]}, f, indent=2)


async def main():
    await QualifierMission().run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass