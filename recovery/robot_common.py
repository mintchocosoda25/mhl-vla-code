"""Shared robot handling for the real SO-101 experiments (used by run_corrector_robot.py and volo/robot_client.py).

What is in this file
  - constants      : joint names, camera devices, start pose
  - robot          : make_robot() with camera drop-out recovery, DryRunRobot that replays a stored episode
  - start pose     : move_to_start_pose()
  - recording      : create_run_dataset() / save_run_dataset()  (LeRobot dataset: 3 videos + joints + actions)
  - step log       : StepLog writes one row per control step to steps.csv

Run in the `lerobot_recovery` env.
"""
import csv, os, time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("RECOVERY_DATA_ROOT", Path(__file__).resolve().parents[1]))   # folder that holds outputs/ and robot_data/
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMS = {"top": "/dev/cam_top", "rack": "/dev/cam_left_wrist", "right_wrist": "/dev/cam_right_wrist"}
START_POSE = np.array([-4.1, -103.7, 96.8, 64.0, -4.3, 2.3], np.float32)   # mean first frame of the 73 training demos
START_MOVE_STEPS = 90                                          # 3 s at 30 Hz
CAM_EVENTS = []                                                # one entry per camera dropout: name, error, seconds paused


# ---------------------------------------------------------------------------------------------------
# joints <-> robot messages
# ---------------------------------------------------------------------------------------------------
def read_state(obs):
    """Joint angles (deg) of one observation as a (6,) array."""
    return np.array([obs[f"{j}.pos"] for j in JOINTS], np.float32)


def to_action(q):
    """(6,) joint target -> the dict the robot expects."""
    return {f"{j}.pos": float(q[n]) for n, j in enumerate(JOINTS)}


# ---------------------------------------------------------------------------------------------------
# real robot, with camera drop-out recovery
# ---------------------------------------------------------------------------------------------------
def _reconnect_camera(name, cam, orig_read, max_age_ms, give_up_s):
    """Reconnect a lost camera and return its first good frame.  Raises TimeoutError after give_up_s."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < give_up_s:
        try:
            try: cam.disconnect()
            except Exception: pass
            if not os.path.exists(str(cam.config.index_or_path)): time.sleep(0.5); continue
            time.sleep(1.0)                                    # let udev finish creating the node
            cam.connect()
            return orig_read(max_age_ms=max_age_ms)
        except KeyboardInterrupt: raise
        except Exception as e:
            print(f"[CAMERA] {name} reconnect failed ({type(e).__name__}); retrying..."); time.sleep(1.0)
    raise TimeoutError


def _resilient_read(name, cam, orig_read, max_age_ms, give_up_s=60):
    """Wrap a camera's read_latest: on a stale or failed frame, wait for the camera to come back.

    The robot receives no new action meanwhile, so it holds its last commanded position.
    """
    def read(*args, **kw):
        try:
            return orig_read(max_age_ms=max_age_ms)
        except Exception as e:                                 # stale frame, dead read thread, device gone
            t0 = time.perf_counter(); err = f"{type(e).__name__}: {e}"
            print(f"\n[CAMERA] {name} lost ({err}). Robot holds position; reconnecting...")
            try:
                frame = _reconnect_camera(name, cam, orig_read, max_age_ms, give_up_s)
            except TimeoutError:
                CAM_EVENTS.append({"camera": name, "error": err, "paused_s": None})
                raise RuntimeError(f"camera {name} did not come back within {give_up_s}s") from e
            dt = time.perf_counter() - t0
            CAM_EVENTS.append({"camera": name, "error": err, "paused_s": round(dt, 1)})
            print(f"[CAMERA] {name} back after {dt:.1f}s. Continuing.")
            return frame
    return read


def make_robot(port, robot_id, max_frame_age_ms=3000):
    """SO-101 follower with the 3 cameras (640x480, 30 fps, MJPG)."""
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    cams = {n: OpenCVCameraConfig(index_or_path=p, fps=30, width=640, height=480, fourcc="MJPG", warmup_s=3) for n, p in CAMS.items()}
    robot = SO101Follower(SOFollowerRobotConfig(port=port, id=robot_id, cameras=cams))
    # The lerobot fork rejects frames older than 500 ms and never recovers a camera that dropped off USB.
    # read_latest is wrapped here so that the fork itself stays unedited.
    for name, cam in robot.cameras.items():
        cam.read_latest = _resilient_read(name, cam, cam.read_latest, max_frame_age_ms)
    return robot


# ---------------------------------------------------------------------------------------------------
# dry run: a stored episode instead of the robot
# ---------------------------------------------------------------------------------------------------
class DryRunRobot:
    """Feeds a stored episode as observations; send_action does nothing."""

    def __init__(self, root, episode):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        self.ds = LeRobotDataset("local/dry", root=root, video_backend="pyav")
        e = self.ds.meta.episodes[episode]
        self.lo, self.hi, self.i = int(e["dataset_from_index"]), int(e["dataset_to_index"]), 0

    def connect(self): pass
    def disconnect(self): pass
    def send_action(self, a): return a
    def done(self): return self.lo + self.i >= self.hi

    def get_observation(self):
        it = self.ds[self.lo + self.i]; self.i += 1
        obs = {f"{j}.pos": float(it["observation.state"][n]) for n, j in enumerate(JOINTS)}
        for c in CAMS: obs[c] = (it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return obs


# ---------------------------------------------------------------------------------------------------
# start pose
# ---------------------------------------------------------------------------------------------------
def start_pose_path(q_from):
    """Joint targets that go from q_from to the start pose in a straight line over 3 s."""
    return [q_from + (START_POSE - q_from) * (i / START_MOVE_STEPS) for i in range(1, START_MOVE_STEPS + 1)]


def move_to_start_pose(robot):
    """Move the arm slowly to the start pose so that every run starts from the same place."""
    cur = robot.bus.sync_read("Present_Position")
    print("moving to start pose", START_POSE.tolist())
    for q in start_pose_path(np.array([cur[j] for j in JOINTS], np.float32)):
        robot.send_action(to_action(q)); time.sleep(1 / 30)
    time.sleep(0.5)


# ---------------------------------------------------------------------------------------------------
# recording the run as a LeRobot dataset (same layout as lerobot-record output)
# ---------------------------------------------------------------------------------------------------
def create_run_dataset(ds_root, fps, cam_keys):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    names = [f"{j}.pos" for j in JOINTS]
    feats = {"action": {"dtype": "float32", "shape": (6,), "names": names},
             "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
             **{f"observation.images.{c}": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]} for c in cam_keys}}
    print("recording dataset to", ds_root)
    return LeRobotDataset.create(f"local/{Path(ds_root).name}", fps, root=ds_root, robot_type="so_follower", features=feats,
                                 use_videos=True, image_writer_threads=4 * len(cam_keys))


def record_frame(dataset, obs, state, action, task, cam_keys):
    dataset.add_frame({"observation.state": state, "action": action.astype(np.float32),
                       **{f"observation.images.{c}": obs[c] for c in cam_keys}, "task": task})


def save_run_dataset(dataset, ds_root):
    print("saving episode (encoding videos)..."); dataset.save_episode()
    if hasattr(dataset, "finalize"): dataset.finalize()
    print("dataset saved:", ds_root)


# ---------------------------------------------------------------------------------------------------
# steps.csv
# ---------------------------------------------------------------------------------------------------
def joint_columns(state, action):
    """state_<joint> and action_<joint> columns of one step."""
    return {**{f"state_{j}": round(float(state[n]), 2) for n, j in enumerate(JOINTS)},
            **{f"action_{j}": round(float(action[n]), 2) for n, j in enumerate(JOINTS)}}


class StepLog:
    """One row per control step, written to steps.csv as the run goes; the rows are also kept for the summary."""

    def __init__(self, path):
        self.file = open(path, "w", newline=""); self.writer = None; self.rows = []

    def add(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=row.keys()); self.writer.writeheader()
        self.writer.writerow(row); self.rows.append(row)

    def close(self): self.file.close()
