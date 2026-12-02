#!/usr/bin/env python
"""SmolVLA policy server that speaks the openpi websocket protocol VoLoAgent expects.

  robot_client.py  <-->  VoLoAgent proxy :8001  <-->  this server :8000

VoLoAgent connects, reads one metadata frame, then alternates
  observation (msgpack)  ->  {"actions": float32 (H, 6)}.
Wire keys (chosen here, mirrored by the client):
  prompt                               -> SmolVLA task string (VoLoAgent rewrites it to the current subgoal)
  observation/exterior_image_1_left    -> observation.images.top          (HWC uint8 RGB)
  observation/wrist_image_left         -> observation.images.right_wrist
  observation/rack_image               -> observation.images.rack
  observation/state                    -> observation.state (6,)

--fixed-task: SmolVLA always gets this sentence, whatever VoLoAgent sends.  Used with the model trained on
a single sentence (the robot runs of 2026-11-26): VoLo's subgoal sentences then never reach the policy.

Run in the `lerobot_recovery` env.
"""
import argparse, asyncio, logging, time

import numpy as np, torch, websockets
from vlm_orchestrator.utils import codec
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

log = logging.getLogger("smolvla_server")
KEYMAP = {"observation/exterior_image_1_left": "observation.images.top",
          "observation/wrist_image_left": "observation.images.right_wrist",
          "observation/rack_image": "observation.images.rack"}


class Server:
    def __init__(self, path, device="cuda", fixed_task=""):
        self.fixed_task = fixed_task
        self.policy = SmolVLAPolicy.from_pretrained(path).to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=path)
        self.last_prompt = None             # to notice when VoLo changes the instruction
        self.n = 0; self.prompts = []       # for the log line at disconnect

    # ---- one inference ---------------------------------------------------------------------------
    def _note_prompt(self, prompt):
        """VoLoAgent sends no reset: drop the old action chunk whenever its instruction changes."""
        if prompt == self.last_prompt: return
        self.policy.reset(); self.prompts.append(prompt); self.last_prompt = prompt
        log.info("prompt -> %r (policy reset)", prompt)

    def _to_batch(self, obs, prompt):
        """Wire message -> SmolVLA input (images as CHW float in 0..1)."""
        batch = {"task": self.fixed_task or prompt, "observation.state": torch.from_numpy(np.asarray(obs["observation/state"], np.float32))}
        for wire_key, key in KEYMAP.items():
            batch[key] = torch.from_numpy(np.ascontiguousarray(obs[wire_key])).permute(2, 0, 1).float() / 255.0
        return self.pre(batch)

    @torch.no_grad()
    def infer(self, obs):
        prompt = obs.get("prompt", "")
        if isinstance(prompt, bytes): prompt = prompt.decode()
        self._note_prompt(prompt)
        chunk = self.policy.predict_action_chunk(self._to_batch(obs, prompt))      # (1, H, 6), normalized
        self.n += 1
        return {"actions": self.post(chunk)[0].float().cpu().numpy().astype(np.float32)}

    # ---- websocket connection ----------------------------------------------------------------------
    async def handle(self, ws):
        await ws.send(codec.packb({"policy": "smolvla", "action_dim": 6}))
        log.info("client connected")
        try:
            async for raw in ws:
                obs = {(k.decode() if isinstance(k, bytes) else k): v for k, v in codec.unpackb(raw).items()}
                t = time.time(); out = await asyncio.to_thread(self.infer, obs)
                out["server_timing"] = {"infer_ms": (time.time() - t) * 1000}
                await ws.send(codec.packb(out))
        except websockets.ConnectionClosed:
            pass
        log.info("client disconnected after %d inferences; prompts seen: %s", self.n, self.prompts)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-path", required=True); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fixed-task", default="", help="always give SmolVLA this sentence (the one it was trained on), whatever VoLoAgent sends; "
                    "a changed VoLo instruction still resets the action chunk")
    return ap.parse_args()


async def main():
    a = parse_args(); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    server = Server(a.policy_path, fixed_task=a.fixed_task)
    async with websockets.serve(server.handle, "127.0.0.1", a.port, compression=None, max_size=None, ping_interval=None):
        log.info("SmolVLA server ready on ws://127.0.0.1:%d", a.port); await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
