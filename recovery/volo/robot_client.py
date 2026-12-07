#!/usr/bin/env python
"""Real SO-101 client for VoLoAgent.

  robot (this script)  <-- websocket, openpi protocol -->  VoLoAgent proxy :8001  <-->  smolvla_server.py :8000

Every time the action queue is empty this script sends the 3 camera images + joints to VoLoAgent and
receives a 50-step action chunk; the first --n-action-steps are executed at 30 Hz.  VoLoAgent decides
the instruction for SmolVLA and runs its VLM checks inside that request, so while the VLM is thinking
the request has not returned yet and the arm simply holds its last commanded position.

What this script does with a VLM verdict
  original VoLo check (what the robot runs of 2026-11-26 used)
    --stop-when-done   : last subgoal reported complete -> leave the loop and HOLD the position
    --stop-on-failure  : failure reported               -> leave the loop and HOLD the position
  task-spec judge (VOLO_TASK_SPEC set for the VoLo proxy; every verdict then carries a `recover` field)
    failure / retry -> move back to the start pose and start over as a new VoLo episode (at most --max-retries times)
    failure / stop  -> leave the loop and hold
    complete        -> leave the loop and hold
"Hold" means torque stays on until Enter is pressed.

Layout of this file
  parse_args()            command line
  wire helpers            decoding of the msgpack replies
  VoLoSession             one run: talks to VoLo, keeps the action queue, decides when to stop
  write_summary()         summary.json
  main()                  setup, control loop, saving

Robot handling (camera reconnect, --go-start, dataset recording) is shared with run_corrector_robot.py.
Run in the `lerobot_recovery` env.  `--dry-run-root` replays a stored episode instead of the robot.
"""
import argparse, json, sys, time
from collections import deque
from pathlib import Path

import numpy as np
from websockets.sync.client import connect
from vlm_orchestrator.utils import codec

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import robot_common as rc  # noqa: E402
from lerobot.utils.robot_utils import precise_sleep  # noqa: E402

# camera name -> key in the websocket message (mirrored by smolvla_server.py)
WIRE = {"top": "observation/exterior_image_1_left", "right_wrist": "observation/wrist_image_left", "rack": "observation/rack_image"}
HOLD_AT_START_STEPS = 15          # after going back to the start pose on a retry, stay there 0.5 s
STALE_IMAGE_MS = 200              # after waiting longer than this for VoLo, read the cameras again
STALE_PLAN_MS = 1000              # after waiting longer than this (a VLM check), the chunk is from the old image: ask again


# ---------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Pick up the inoculation loop and spread the sample on the petri dish.")
    ap.add_argument("--ws-port", type=int, default=8001, help="VoLoAgent proxy port (8000 = talk to the SmolVLA server directly, no VoLo)")
    # robot and timing
    ap.add_argument("--port", default="/dev/so101_right_follower"); ap.add_argument("--robot-id", default="so101_right_follower")
    ap.add_argument("--episode-time-s", type=float, default=90, help="robot motion time; time spent waiting for the VLM is not counted")
    ap.add_argument("--max-wall-s", type=float, default=600, help="hard limit on real time including VLM waits")
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--n-action-steps", type=int, default=50)
    ap.add_argument("--go-start", action="store_true"); ap.add_argument("--max-frame-age-ms", type=int, default=1000)
    # what to do with a verdict
    ap.add_argument("--stop-when-done", action="store_true", help="(generic VoLo check only) exit the loop when VoLo reports the last subgoal complete")
    ap.add_argument("--stop-on-failure", action="store_true", help="(generic VoLo check only) exit the loop and hold position when VoLo reports a failure")
    ap.add_argument("--max-retries", type=int, default=2, help="how many times a 'retry' verdict may send the arm back to the start pose")
    # output
    ap.add_argument("--out", default=str(rc.ROOT / "outputs/volo/robot_runs")); ap.add_argument("--tag", default="volo")
    ap.add_argument("--no-record", action="store_true"); ap.add_argument("--dataset-root", default="")
    # dry run
    ap.add_argument("--dry-run-root", default=""); ap.add_argument("--dry-run-episode", type=int, default=0); ap.add_argument("--max-steps", type=int, default=0)
    return ap.parse_args()


# ---------------------------------------------------------------------------------------------------
# wire helpers: msgpack gives bytes for keys and strings
# ---------------------------------------------------------------------------------------------------
def text(v):
    return v.decode() if isinstance(v, bytes) else v


def text_keys(d):
    return {text(k): v for k, v in d.items()}


def text_dict(d):
    return {text(k): text(v) for k, v in d.items()}


def decode_subgoals(subgoals):
    return [text_dict(s) if isinstance(s, dict) else text(s) for s in subgoals]


# ---------------------------------------------------------------------------------------------------
# one run with VoLo
# ---------------------------------------------------------------------------------------------------
class VoLoSession:
    """Talks to VoLo, keeps the action queue and the event log, and decides when the run must stop."""

    def __init__(self, a, stamp):
        self.a, self.stamp = a, stamp
        self.ws = connect(f"ws://127.0.0.1:{a.ws_port}", compression=None, max_size=None, ping_interval=None, open_timeout=60)
        meta = text_keys(codec.unpackb(self.ws.recv()))
        print("connected to", a.ws_port, {k: v for k, v in meta.items() if not isinstance(v, (bytes, np.ndarray))})
        self.plan = deque()                 # joint targets still to send
        self.events = []                    # plan / instruction / vlm_check / retry / flush, saved in events.json
        self.instruction = None             # sentence VoLo currently sends to the policy
        self.subgoal_idx = None             # VoLo's current subgoal
        self.subgoals = None                # VoLo's current subgoal list (changes when VoLo re-plans)
        self.n_subgoals = 1
        self.n_subgoals_checked = 1         # length of the list that the verdict of the current reply is about
        self.last_check = None              # last verdict that was new
        self.last_check_key = None          # (attempt, VoLo's check counter) of that verdict
        self.attempt = 0                    # number of retries done
        self.expect_plan = True             # the next reply with a subgoal list is the plan of a new episode
        self.wait_total_s = 0.0             # time spent waiting for VoLo
        self.t = 0; self.t_start = time.perf_counter()

    def close(self):
        try: self.ws.close()
        except Exception: pass

    def log_event(self, kind, **kw):
        wall = time.perf_counter() - self.t_start
        self.events.append({"step": self.t, "wall_s": round(wall, 1), "type": kind, **kw})
        print(f"[step {self.t:4d} | {wall:6.1f}s] {kind}: " + json.dumps(kw, ensure_ascii=False)[:260])

    # ---- request / reply -----------------------------------------------------------------------
    def _request(self, obs, state):
        """Send the observation, wait for the reply (VoLo may run a VLM check inside).  Returns (reply, wait in ms)."""
        msg = {"prompt": self.a.task, "__episode_id": f"robot-{self.stamp}-try{self.attempt}", "__step": self.t,
               "observation/state": state, **{WIRE[c]: np.ascontiguousarray(obs[c]) for c in rc.CAMS}}
        left_s = max(0.1, self.a.max_wall_s - (time.perf_counter() - self.t_start))      # --max-wall-s also limits this wait
        ts = time.perf_counter(); self.ws.send(codec.packb(msg)); reply = text_keys(codec.unpackb(self.ws.recv(timeout=left_s)))
        wait_ms = (time.perf_counter() - ts) * 1e3; self.wait_total_s += wait_ms / 1e3
        return reply, wait_ms

    def _queue_actions(self, reply):
        acts = np.asarray(reply["actions"], np.float32)
        self.plan.extend(acts[: self.a.n_action_steps])

    def _note_plan_and_instruction(self, reply):
        """Log the subgoal list (new episode, or changed by a re-plan) and every change of the instruction."""
        self.n_subgoals_checked = self.n_subgoals       # a verdict in this reply was made before any re-plan in it
        if reply.get("orchestrator_subgoals") is not None:
            subgoals = decode_subgoals(reply["orchestrator_subgoals"])
            if self.expect_plan or subgoals != self.subgoals:
                self.log_event("plan", subgoals=subgoals)
                if self.expect_plan: self.n_subgoals_checked = max(1, len(subgoals))
            self.expect_plan = False; self.subgoals = subgoals; self.n_subgoals = max(1, len(subgoals))
        new = text(reply.get("orchestrator_instruction")) or self.a.task
        if new != self.instruction: self.instruction = new; self.log_event("instruction", text=new)

    def _fresh_check(self, reply, wait_ms):
        """The VLM verdict of this reply if it is a new one, else None.

        VoLo repeats its last verdict on every reply.  It also sends the number of the request in which that
        verdict was made (orchestrator_vlm_check_step); the verdict is new only when that number is new.
        """
        chk = reply.get("orchestrator_vlm_check")
        if chk is None: return None
        chk = text_dict(text_keys(chk)); last = self.last_check
        from_before_retry = chk.get("check_step") is not None and last is not None and int(chk["check_step"]) <= int(last.get("check_step", -1))
        if from_before_retry: return None
        check_no = reply.get("orchestrator_vlm_check_step")
        if check_no is not None:
            key = (self.attempt, int(check_no))                 # VoLo counts from 0 again after a retry
            if key == self.last_check_key: return None
            self.last_check_key = key
        elif not (chk != last or wait_ms > 1000): return None   # proxy without the number: content changed or a long wait
        self.last_check = chk; self.log_event("vlm_check", wait_s=round(wait_ms / 1e3, 1), **chk)
        return chk

    # ---- acting on a verdict ---------------------------------------------------------------------
    def _start_retry(self, chk, state):
        """Queue the way back to the start pose; the next request then opens a new VoLo episode."""
        self.attempt += 1; self.log_event("retry", attempt=self.attempt, reason=chk.get("reason", ""))
        self.plan.clear(); self.expect_plan = True
        self.plan.extend(rc.start_pose_path(state))                         # 3 s, recorded like any other step
        self.plan.extend(rc.START_POSE.copy() for _ in range(HOLD_AT_START_STEPS))

    def _act_on_task_spec_verdict(self, chk, state):
        """Task-spec judge only.  Returns a stop reason, or None to go on (possibly after starting a retry)."""
        if chk.get("status") == "complete": return "VoLo: task complete"
        if chk["recover"] == "retry" and self.attempt < self.a.max_retries:
            self._start_retry(chk, state); return None
        return "VoLo: failure, " + chk.get("reason", "") + (" (retries used up)" if chk["recover"] == "retry" else "")

    def _stop_reason_generic(self, chk, checked_idx):
        """Original VoLo check, with --stop-when-done / --stop-on-failure.  Returns a stop reason or None."""
        a = self.a
        if a.stop_when_done and chk.get("status") == "complete" and checked_idx is not None and int(checked_idx) >= self.n_subgoals_checked - 1:
            return "VoLo: last subgoal complete"
        if a.stop_on_failure and not chk.get("recover") and chk.get("status") == "failure":
            return "VoLo: failure, " + str(chk.get("reason", ""))
        return None

    def refill(self, obs, state):
        """Ask VoLo for the next action chunk and handle its verdict.

        Returns (stop reason or None, wait in ms, was there a new VLM verdict).
        """
        reply, wait_ms = self._request(obs, state)
        self._queue_actions(reply)
        self._note_plan_and_instruction(reply)
        checked_idx = self.subgoal_idx      # the subgoal this reply's verdict is about (VoLo has already advanced the index)
        self.subgoal_idx = reply.get("orchestrator_subgoal_idx", self.subgoal_idx)
        chk = self._fresh_check(reply, wait_ms)
        stop = None
        if chk is not None and chk.get("recover"):
            stop = self._act_on_task_spec_verdict(chk, state)
        if stop is None and reply.get("orchestrator_flush_actions"): self.log_event("flush")
        if stop is None and chk is not None:
            stop = self._stop_reason_generic(chk, checked_idx)
        return stop, wait_ms, chk is not None

    # ---- steps.csv ---------------------------------------------------------------------------------
    def step_row(self, requested, wait_ms, checked, state, action):
        return {"step": self.t, "sec": round(time.perf_counter() - self.t_start, 3), "requested": int(requested), "wait_ms": round(wait_ms, 1),
                "vlm_check": int(checked), "status": (self.last_check or {}).get("status", ""),
                "subgoal_idx": self.subgoal_idx if self.subgoal_idx is not None else "", "attempt": self.attempt,
                "instruction": self.instruction, **rc.joint_columns(state, action)}


# ---------------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------------
def write_summary(run_dir, s, n_steps, stop_reason):
    json.dump(s.events, open(run_dir / "events.json", "w"), indent=1, ensure_ascii=False)
    checks = [e for e in s.events if e["type"] == "vlm_check"]
    summ = {"steps": n_steps, "motion_s": round(n_steps / s.a.fps, 1), "wall_s": round(time.perf_counter() - s.t_start, 1),
            "waiting_for_volo_s": round(s.wait_total_s, 1), "stop_reason": stop_reason, "retries": s.attempt,
            "vlm_checks": len(checks), "vlm_wait_median_s": float(np.median([e["wait_s"] for e in checks])) if checks else None,
            "verdicts": {st: sum(e.get("status") == st for e in checks) for st in sorted({e.get("status") for e in checks})},
            "instructions": [e["text"] for e in s.events if e["type"] == "instruction"], "flushes": sum(e["type"] == "flush" for e in s.events),
            "camera_dropouts": len(rc.CAM_EVENTS), "camera_events": rc.CAM_EVENTS}
    json.dump(summ, open(run_dir / "summary.json", "w"), indent=1, ensure_ascii=False)
    print("summary:", json.dumps(summ, ensure_ascii=False)); print("saved:", run_dir)


# ---------------------------------------------------------------------------------------------------
# main: setup, control loop, saving
# ---------------------------------------------------------------------------------------------------
def main():
    a = parse_args(); dry = bool(a.dry_run_root); cam_keys = list(rc.CAMS)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(a.out) / f"{stamp}_{a.tag}{'_dry' if dry else ''}"; run_dir.mkdir(parents=True, exist_ok=True)

    # ---- setup: VoLo connection, robot, output ----
    s = VoLoSession(a, stamp)
    robot = rc.DryRunRobot(a.dry_run_root, a.dry_run_episode) if dry else rc.make_robot(a.port, a.robot_id, a.max_frame_age_ms)
    dataset = None
    if not a.no_record:
        a.dataset_root = str(Path(a.dataset_root) if a.dataset_root else rc.ROOT / "robot_data/local" / f"{a.tag}_{stamp}{'_dry' if dry else ''}")
        dataset = rc.create_run_dataset(Path(a.dataset_root), a.fps, cam_keys)
    json.dump(vars(a), open(run_dir / "args.json", "w"), indent=1)
    robot.connect(); print(f"robot connected ({'DRY RUN, nothing is sent' if dry else a.port}). Ctrl+C to stop.")
    if a.go_start and not dry: rc.move_to_start_pose(robot)

    # ---- control loop ----
    log = rc.StepLog(run_dir / "steps.csv")
    max_steps = a.max_steps or int(a.episode_time_s * a.fps)
    stop_reason = "time limit"; hold = False; s.t_start = time.perf_counter()
    try:
        while s.t < max_steps and not (dry and robot.done()):
            if time.perf_counter() - s.t_start > a.max_wall_s: stop_reason = "wall-clock limit"; break
            t0 = time.perf_counter()
            obs = robot.get_observation(); state = rc.read_state(obs)

            # queue empty: ask VoLo (the arm holds its last position while VoLo and the VLM answer)
            wait_ms = 0.0; requested = checked = False
            if not s.plan:
                stop, wait_ms, checked = s.refill(obs, state); requested = True
                if stop: stop_reason = stop; hold = True; break
                if wait_ms > STALE_IMAGE_MS and not dry:        # the scene image is stale after a long wait
                    obs = robot.get_observation(); state = rc.read_state(obs)
                    if wait_ms > STALE_PLAN_MS:                 # so is the chunk: VoLo made it from the image sent before the VLM check
                        s.plan.clear(); stop, _, _ = s.refill(obs, state)
                        if stop: stop_reason = stop; hold = True; break
                t0 = time.perf_counter()

            # act and record
            action = s.plan.popleft()
            robot.send_action(rc.to_action(action))
            if dataset is not None: rc.record_frame(dataset, obs, state, action, a.task, cam_keys)
            log.add(s.step_row(requested, wait_ms, checked, state, action)); s.t += 1
            if not dry: precise_sleep(max(0.0, 1.0 / a.fps - (time.perf_counter() - t0)))
    except TimeoutError:
        stop_reason = "wall-clock limit (no reply from VoLo)"; hold = True
    except KeyboardInterrupt:
        stop_reason = "stopped by user"; print("\nstopped by user")
    finally:
        # ---- stop = hold position (torque is released only by disconnect), then save ----
        log.close(); print("\n=== " + stop_reason + " ===")
        if hold and not dry:
            try: input("arm is HOLDING its position. Support the arm, then press Enter to release the torque... ")
            except (KeyboardInterrupt, EOFError): pass
        robot.disconnect(); s.close()
        if dataset is not None and log.rows: rc.save_run_dataset(dataset, a.dataset_root)
        write_summary(run_dir, s, len(log.rows), stop_reason)


if __name__ == "__main__":
    main()
