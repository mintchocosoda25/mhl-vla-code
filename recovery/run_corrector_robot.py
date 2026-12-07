#!/usr/bin/env python
"""Run SmolVLA on the real SO-101, with or without the VLA-Corrector.  Synchronous chunks (no RTC, no EMA).

The corrector repo only ships a simulator evaluation loop (lerobot_eval_modified_detection.py).
This is the same per-step logic for a real robot:
  every control step
    1. read cameras + joints
    2. corrector: image features of the frame, mismatch score, alarm          (corrector_monitor.py)
    3. mode=correct and alarm: drop the rest of the action queue, re-plan now with guidance
    4. queue empty -> SmolVLA predicts a 50-step chunk, the first n_action_steps are queued
    5. send the next action; ask the corrector what change it expects k steps ahead

Modes
  baseline : SmolVLA only (corrector not loaded)
  detect   : corrector scores + alarms are logged, the robot is driven exactly like baseline
  correct  : alarms truncate the queue and trigger a guided re-plan (the paper's method)

--skills : skill-split model; the operator presses Enter to give the next sentence     (skill_switch.py)

Output per run (in --out/<time>_<mode>/): args.json, steps.csv, summary.json, plus a LeRobot dataset of the run.
Run in the `lerobot_recovery` env.  `--dry-run-root` replays a stored episode instead of the robot
(nothing is sent anywhere) to check the loop without hardware.
"""
import argparse, dataclasses, json, sys, time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla_modified.configuration_smolvla_modified import SmolVLAModifiedConfig
from lerobot.policies.smolvla_modified.modeling_smolvla_modified import SmolVLAModifiedPolicy
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.robot_utils import precise_sleep

sys.path.insert(0, str(Path(__file__).parent))
import robot_common as rc
from corrector_monitor import Check, CorrectorMonitor
from skill_switch import SKILL_TASKS, SkillSwitcher

DEFAULT_OUT = str(rc.ROOT / "outputs/corrector/robot_runs")
SKILLS_OUT = str(rc.ROOT / "outputs/skill_runs")


# ---------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    # what to run
    ap.add_argument("--mode", choices=["baseline", "detect", "correct"], required=True)
    ap.add_argument("--policy-path", default=str(rc.ROOT / "outputs/train/smolvla_petri_spread_v6_73ep/compat_lerobot051"))
    ap.add_argument("--corrector", default=str(rc.ROOT / "outputs/corrector/ckpt_73ep_k10"))
    ap.add_argument("--task", default="Pick up the inoculation loop and spread the sample on the petri dish.")
    # robot and timing
    ap.add_argument("--port", default="/dev/so101_right_follower"); ap.add_argument("--robot-id", default="so101_right_follower")
    ap.add_argument("--episode-time-s", type=float, default=90); ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--n-action-steps", type=int, default=10, help="actions executed per 50-step chunk before re-planning")
    ap.add_argument("--go-start", action="store_true", help="before the run, move the arm slowly to the mean start pose of the training demos")
    ap.add_argument("--max-frame-age-ms", type=int, default=1000, help="camera frame age that counts as a dropout and triggers hold + reconnect (fork default is 500)")
    # corrector
    ap.add_argument("--k", type=int, default=10, help="corrector horizon in control steps (must match the trained corrector)")
    ap.add_argument("--eta", type=float, default=1.0, help="guidance strength in correct mode")
    ap.add_argument("--thr", nargs="*", default=[], help="override threshold fields, e.g. base_noise_floor=0.45 trigger_consecutive_steps=10 cooldown_steps=30")
    # skill-split model
    ap.add_argument("--skills", action="store_true", help="skill-split model: start with skill 1, press Enter in this terminal for the next sentence; "
                    "Enter after the last skill ends the run")
    ap.add_argument("--pose-hint-data", default=str(rc.ROOT / "robot_data/local/petri_spread_v6_skills"),
                    help="skill-split dataset whose skill-end poses are used for the live 'press Enter now' hint")
    ap.add_argument("--switch-at", type=int, nargs="*", default=[], help="(dry run / scripted) switch to the next skill at these steps instead of Enter")
    # output
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--no-record", action="store_true", help="do not save a LeRobot dataset (video + joints + actions) of the run")
    ap.add_argument("--dataset-root", default="", help="default: robot_data/local/corrector_<mode>_<time>")
    # dry run
    ap.add_argument("--dry-run-root", default="", help="replay this stored dataset instead of using the robot")
    ap.add_argument("--dry-run-episode", type=int, default=0); ap.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args()
    if a.skills:
        a.task = SKILL_TASKS[0]
        if a.out == DEFAULT_OUT: a.out = SKILLS_OUT
    return a


# ---------------------------------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------------------------------
def load_policy(a):
    """SmolVLA from the checkpoint, wrapped in the corrector fork's 'modified' class (needed for guided re-planning)."""
    base = PreTrainedConfig.from_pretrained(a.policy_path)          # the checkpoint's own SmolVLA config
    cfg = SmolVLAModifiedConfig(**{f.name: getattr(base, f.name) for f in dataclasses.fields(base)})   # same as the upstream eval script
    cfg.pretrained_path = a.policy_path; cfg.device = "cuda"
    cfg.n_action_steps = a.n_action_steps; cfg.safety_guidance_eta = a.eta if a.mode == "correct" else 0.0
    policy = SmolVLAModifiedPolicy.from_pretrained(a.policy_path, config=cfg).to(torch.device("cuda")).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=a.policy_path)
    return policy, cfg, pre, post


def plan_chunk(policy, post, batch, guide, n_action_steps):
    """Predict one action chunk; with `guide` (after an alarm) the corrector steers the denoising.

    Returns (actions to send, normalized actions for the corrector), n_action_steps each.
    """
    g = guide is not None
    out = policy.predict_action_chunk_with_aux(
        batch, guidance_replan=g, guidance_current_z_t=guide["z"] if g else None, guidance_current_z_hist_t=None,
        guidance_current_delta_z_t=guide["real"] if g else None, guidance_current_delta_z_right=guide["pred"] if g else None,
        guidance_apply_every=1, guidance_loss_objective="attract_delta_z_correction", guidance_compare_baseline=False)
    acts = post(out["actions"])[0].float().cpu().numpy(); raw = out["raw_actions"][0].float().cpu().numpy()
    return acts[:n_action_steps], raw[:n_action_steps]


# ---------------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------------
def default_dataset_root(a, run_dir, dry):
    kind = "skills" if a.skills else "corrector"
    return rc.ROOT / "robot_data/local" / f"{kind}_{a.mode}_{run_dir.name[:15]}{'_dry' if dry else ''}"


def step_row(t, sec, loop_s, infer_ms, chk, replanned, guided, state, action, skill=None):
    num = lambda v: round(v, 4) if v == v else ""             # NaN -> empty cell
    return {"step": t, **({"skill": skill + 1} if skill is not None else {}), "sec": round(sec, 3),
            "loop_ms": round(loop_s * 1e3, 1), "infer_ms": round(infer_ms, 1),
            "E": num(chk.error), "threshold": num(chk.threshold), "alarm": int(chk.alarm),
            "replanned": int(replanned), "guided": int(guided), **rc.joint_columns(state, action)}


def write_summary(run_dir, a, rows, wall, dry, monitor, replans, guided, switcher):
    loop_ms = np.array([r["loop_ms"] for r in rows]); errors = np.array([r["E"] for r in rows if r["E"] != ""], float)
    summ = {"mode": a.mode, "steps": len(rows), "wall_s": round(wall, 1), "achieved_fps": round(len(rows) / wall, 1) if not dry else None,
            "loop_ms_median": float(np.median(loop_ms)), "loop_ms_p95": float(np.percentile(loop_ms, 95)),
            "infer_ms_median": float(np.median([r["infer_ms"] for r in rows if r["replanned"]])),
            "E_mean": float(errors.mean()) if len(errors) else None, "alarms": monitor.alarms if monitor else 0,
            "replans": replans, "guided_replans": int(guided),
            "camera_dropouts": len(rc.CAM_EVENTS), "camera_events": rc.CAM_EVENTS,
            **({"skills_reached": switcher.skill + 1, "skill_events": switcher.events} if switcher else {})}
    json.dump(summ, open(run_dir / "summary.json", "w"), indent=1); print("summary:", json.dumps(summ)); print("saved:", run_dir)


# ---------------------------------------------------------------------------------------------------
# main: setup, control loop, saving
# ---------------------------------------------------------------------------------------------------
def main():
    a = parse_args(); dry = bool(a.dry_run_root); dev = torch.device("cuda")

    # ---- setup: policy, corrector, robot, output folders ----
    policy, cfg, pre, post = load_policy(a)
    monitor = CorrectorMonitor(policy, a.corrector, a.k, a.thr, cfg.safety_guidance_eta) if a.mode != "baseline" else None
    cam_keys = [k.split(".")[-1] for k in cfg.image_features]
    robot = rc.DryRunRobot(a.dry_run_root, a.dry_run_episode) if dry else rc.make_robot(a.port, a.robot_id, a.max_frame_age_ms)
    run_dir = Path(a.out) / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.mode}{'_dry' if dry else ''}"; run_dir.mkdir(parents=True, exist_ok=True)
    dataset = None
    if not a.no_record:
        a.dataset_root = str(Path(a.dataset_root) if a.dataset_root else default_dataset_root(a, run_dir, dry))
        dataset = rc.create_run_dataset(Path(a.dataset_root), a.fps, cam_keys)
    json.dump(vars(a), open(run_dir / "args.json", "w"), indent=1)
    robot.connect(); print(f"robot connected ({'DRY RUN, nothing is sent' if dry else a.port}). mode={a.mode}. Ctrl+C to stop.")
    if a.go_start and not dry: rc.move_to_start_pose(robot)
    switcher = SkillSwitcher(a.switch_at, a.pose_hint_data) if a.skills else None

    # ---- control loop ----
    plan, raw_plan = deque(), deque()               # actions to send / the same actions normalized, for the corrector
    guide = None                                    # set by an alarm in correct mode; used by the next re-plan
    replans = guided = 0
    log = rc.StepLog(run_dir / "steps.csv")
    max_steps = a.max_steps or int(a.episode_time_s * a.fps); t = 0; t_start = time.perf_counter()
    elapsed = lambda: time.perf_counter() - t_start
    try:
        while t < max_steps and not (dry and robot.done()):
            t0 = time.perf_counter()

            # skill switch asked for: the new sentence takes effect on this step, the old chunk is dropped
            if switcher and switcher.requested(t):
                task = switcher.advance(t, round(elapsed(), 2), a.fps)
                if task is None: break
                a.task = task; plan.clear(); raw_plan.clear()
                if monitor: monitor.forget_predictions()

            # observation
            obs = robot.get_observation(); state = rc.read_state(obs)
            if switcher: switcher.show_hint(state)
            frame = {"observation.state": state, **{f"observation.images.{c}": obs[c] for c in cam_keys}}
            batch = pre(prepare_observation_for_inference(frame, dev, a.task, "so_follower"))

            # corrector: score the prediction made k steps ago
            chk, z_t = Check(), None
            if monitor:
                z_t = monitor.encode(t, batch); chk = monitor.check(t, z_t)
                if chk.alarm:
                    print(f"[ALARM] step {t} ({t / a.fps:.1f}s) E={chk.error:.3f} > {chk.threshold:.3f}"
                          + (" -> truncate + guided re-plan" if a.mode == "correct" else " (logged only)"))
                    if a.mode == "correct": plan.clear(); raw_plan.clear(); guide = chk.guide

            # re-plan when the queue is empty
            infer_ms = 0.0; replanned = was_guided = False
            if not plan:
                ti = time.perf_counter()
                acts, raw = plan_chunk(policy, post, batch, guide, a.n_action_steps)
                plan.extend(acts); raw_plan.extend(raw)
                infer_ms = (time.perf_counter() - ti) * 1e3
                replanned = True; was_guided = guide is not None; replans += 1; guided += was_guided; guide = None

            # act
            action, raw_action = plan.popleft(), raw_plan.popleft()
            if monitor: monitor.expect(t, z_t, raw_action)
            robot.send_action(rc.to_action(action))

            # record
            if dataset is not None: rc.record_frame(dataset, obs, state, action, a.task, cam_keys)
            log.add(step_row(t, elapsed(), time.perf_counter() - t0, infer_ms, chk, replanned, was_guided, state, action,
                             skill=switcher.skill if switcher else None))
            t += 1
            if not dry: precise_sleep(max(0.0, 1.0 / a.fps - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        # ---- saving ----
        log.close(); robot.disconnect()
        if dataset is not None and log.rows: rc.save_run_dataset(dataset, a.dataset_root)
        if log.rows: write_summary(run_dir, a, log.rows, elapsed(), dry, monitor, replans, guided, switcher)


if __name__ == "__main__":
    main()
