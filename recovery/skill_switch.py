"""Skill switching for the skill-split SmolVLA model (one policy, one sentence per skill).

The operator presses Enter to give the policy the next sentence; Enter after the last skill ends the run.
While a skill runs, a live hint shows how close the arm is to the poses where the demos ended that skill,
so the operator can press Enter at the right moment.

  SkillSwitcher.requested(t)  -> was a switch asked for at this step (Enter, or a scripted step)?
  SkillSwitcher.advance(...)  -> go to the next skill; returns its sentence, or None after the last skill
  SkillSwitcher.show_hint(..) -> print the "press Enter now" hint (at most twice a second)
"""
import os, select, time

import numpy as np

SKILL_TASKS = ["Pick up the inoculation loop.",               # the 3 sentences of the model petri_spread_v6_skills
               "Spread the sample on the petri dish.",
               "Return the inoculation loop to the rack."]
HINT_PERIOD_S = 0.5


class PoseHint:
    """Distance from the current arm pose to the demo end-poses of each skill (5 arm joints, gripper left out)."""

    def __init__(self, dataset_root):
        import pandas as pd
        d = pd.read_parquet(f"{dataset_root}/data/chunk-000/file-000.parquet", columns=["observation.state", "episode_index", "task_index"])
        last = d.groupby("episode_index").tail(1)             # last frame of every skill segment
        self.end_poses = {int(k): np.stack(g["observation.state"].values)[:, :5] for k, g in last.groupby("task_index")}
        self.std = np.concatenate(list(self.end_poses.values())).std(0) + 1e-6
        # "close enough" = 90th percentile of each demo's distance to its nearest other demo
        self.limit = {}
        for k, ref in self.end_poses.items():
            nearest_other = [np.sort(self._distances(r, ref))[1] for r in ref]
            self.limit[k] = float(np.percentile(nearest_other, 90))

    def _distances(self, pose, ref):
        return np.linalg.norm((ref - pose) / self.std, axis=1)

    def distance(self, state, skill):
        return float(self._distances(state[:5], self.end_poses[skill]).min())


class SkillSwitcher:
    def __init__(self, switch_at=(), pose_hint_data=""):
        self.skill = 0                                        # index into SKILL_TASKS
        self.events = []                                      # skill changes, saved in summary.json
        self.switch_at = list(switch_at)                      # scripted switch steps (dry run); Enter is ignored then
        self._pending = []                                    # Enter presses not handled yet
        self._hint = PoseHint(pose_hint_data) if not self.switch_at else None
        self._hint_time = 0.0
        self._poll_enter(); self._pending.clear()             # Enter typed before the run started does not count
        print(f"\n[SKILL 1/3] {SKILL_TASKS[0]}\n  -> press Enter for the next skill (Enter after skill 3 ends the run)\n")

    @property
    def is_last(self): return self.skill == len(SKILL_TASKS) - 1

    def _poll_enter(self):
        # Enter is read with select + os.read on fd 0 inside the control loop.  A background thread blocked in
        # sys.stdin.readline() holds the stdin lock; the video encoder's forked worker processes then hang forever
        # in multiprocessing's _close_stdin() and the episode is never saved (what happened on 2026-11-30).
        if self.switch_at: return
        while select.select([0], [], [], 0)[0]:
            chunk = os.read(0, 1024)
            if not chunk: return
            self._pending.extend(["enter"] * chunk.count(b"\n"))

    def requested(self, t):
        self._poll_enter()
        if not (self._pending or t in self.switch_at): return False
        if self._pending: self._pending.pop(0)
        return True

    def advance(self, t, sec, fps):
        """Next skill.  Returns the new sentence, or None when the last skill was already running (= end the run)."""
        if self.is_last:
            self.events.append({"step": t, "sec": sec, "event": "end"}); print("[SKILL] run ended by Enter")
            return None
        self.skill += 1; task = SKILL_TASKS[self.skill]
        self.events.append({"step": t, "sec": sec, "event": "switch", "skill": self.skill + 1, "task": task})
        print(f"\n[SKILL {self.skill + 1}/3] step {t} ({t / fps:.1f}s): {task}\n")
        return task

    def show_hint(self, state):
        if self._hint is None or time.perf_counter() - self._hint_time <= HINT_PERIOD_S: return
        self._hint_time = time.perf_counter()
        dist, limit = self._hint.distance(state, self.skill), self._hint.limit[self.skill]
        nxt = "end run" if self.is_last else f"skill {self.skill + 2}"
        print(f"\r[skill {self.skill + 1}] distance to demo end-pose {dist:4.1f} (demo range <= {limit:.1f})  "
              + (f">>> OK, press Enter for {nxt} <<<" if dist <= limit else "not yet                        "), end="", flush=True)
