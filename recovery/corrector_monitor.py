"""VLA-Corrector monitor for the real robot: mismatch score and alarm at every control step.

The corrector predicts how the image features will change k steps after an action.  k steps later the
real change is compared with that prediction:
    E_t = 1 - cos(z_t - z_{t-k}, predicted change)
E_t goes through the upstream online threshold (RobustThresholdState, paper defaults unless overridden);
an alarm is raised when E_t stays above the threshold.

Per step, call in this order:  encode() -> check() -> (the robot acts) -> expect().
"""
import ast
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def load_threshold_code():
    """Take the upstream online threshold (RobustThresholdState / robust_threshold_step) out of the fork's eval script."""
    src = Path(__import__("lerobot").__file__).parent / "scripts/lerobot_eval_modified_detection.py"
    tree = ast.parse(src.read_text()); keep = []
    for n in tree.body:
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ("RobustThresholdState", "robust_threshold_step", "_robust_median_mad", "_mad"):
            keep.append(n)
        elif isinstance(n, (ast.ClassDef, ast.FunctionDef)) and ("threshold" in n.name.lower() or "robust" in n.name.lower()):
            keep.append(n)
    ns = {}
    exec("import numpy as np, math\nfrom dataclasses import dataclass, field\nfrom collections import deque\nfrom typing import Any\n", ns)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(src), "exec"), ns)
    return ns


@dataclass
class Check:
    """Result of one step.  error/threshold are NaN when no prediction was due at this step."""
    error: float = float("nan")
    threshold: float = float("nan")
    alarm: bool = False
    guide: dict | None = None        # features the guided re-plan needs (only on an alarm)


def parse_threshold_overrides(items):
    """["base_noise_floor=0.45", "cooldown_steps=30"] -> {"base_noise_floor": 0.45, "cooldown_steps": 30}"""
    out = {}
    for item in items:
        key, val = item.split("=")
        out[key] = float(val) if "." in val else int(val)
    return out


class CorrectorMonitor:
    def __init__(self, policy, corrector_path, k, threshold_overrides, eta):
        from lerobot.safety.siglip_dynamics_mlp import SiglipDynamicsPredictor
        self.policy, self.k = policy, k
        self.predictor = SiglipDynamicsPredictor(corrector_path, device="cuda")
        policy.set_safety_predictor(self.predictor.model, action_dim=int(self.predictor.action_dim),
                                    model_type=str(getattr(self.predictor, "model_type", "mlp")), eta=float(eta))
        ns = load_threshold_code(); kw = parse_threshold_overrides(threshold_overrides)
        self.thr_state, self.thr_step = ns["RobustThresholdState"](**kw), ns["robust_threshold_step"]
        self.z_hist = {}             # step -> image features of that step
        self.pending = deque()       # (step at which it is due, predicted feature change)
        self.alarms = 0
        print(f"corrector loaded: {corrector_path} | k={k} | threshold overrides={kw or 'none (paper defaults)'}")

    def forget_predictions(self):
        """Skill switch: predictions made for the old sentence's actions are not checked against the new skill."""
        self.z_hist.clear(); self.pending.clear()

    def encode(self, t, batch):
        """Image features z_t of the current frame: tokens of all cameras, one after another."""
        with torch.no_grad():
            imgs, _ = self.policy.prepare_images(batch)
            z_t = torch.cat([self.policy.model.vlm_with_expert.embed_image(im) for im in imgs], dim=1)[0].float().cpu().numpy()
        self.z_hist[t] = z_t; self.z_hist.pop(t - self.k - 2, None)
        return z_t

    def _mismatch(self, dz_real, dz_pred):
        den = np.linalg.norm(dz_real) * np.linalg.norm(dz_pred)
        return 1.0 - (float((dz_real * dz_pred).sum() / den) if den > 0 else 0.0)

    def check(self, t, z_t):
        """Score the prediction made k steps ago, if one is due now."""
        while self.pending and self.pending[0][0] < t: self.pending.popleft()
        if not (self.pending and self.pending[0][0] == t and (t - self.k) in self.z_hist):
            return Check()
        dz_pred = self.pending.popleft()[1]; dz_real = z_t - self.z_hist[t - self.k]
        if np.linalg.norm(dz_real) < 1e-4:                    # identical frames: avoid a 0/0 direction
            dz_real = dz_real + np.random.randn(*dz_real.shape).astype(np.float32) * 1e-4
        error = self._mismatch(dz_real, dz_pred)
        threshold, alarm = self.thr_step(error, self.thr_state); alarm = bool(alarm)
        if not alarm:
            return Check(error, threshold)
        self.alarms += 1
        return Check(error, threshold, True, dict(z=z_t, real=dz_real.astype(np.float32), pred=np.asarray(dz_pred, np.float32)))

    def expect(self, t, z_t, raw_action):
        """Ask the corrector what feature change this action should cause; it is checked k steps later."""
        self.pending.append((t + self.k, self.predictor.predict_delta_z(z_t, raw_action[: self.predictor.action_dim])))
