"""Fine-tuned SmolVLA policy for Reality Check.

Snapshot layout (the Hugging Face model repo root is mounted at /weights):
    /weights/policy/      lerobot-train `pretrained_model` folder (config, safetensors, processors)
    /weights/smolvlm2/    HuggingFaceTB/SmolVLM2-500M-Video-Instruct (backbone config + tokenizer)
`cloud/modal_app.py export` builds that layout and rewrites the backbone hub id to /weights/smolvlm2.

Training data (w3joe/reality-check-dataset) conventions this adapter mirrors:
    observation.state = 6 joint positions + gripper opening (0 closed, 1 open)
    action            = next ABSOLUTE joint positions + gripper command
    cameras           = wrist -> camera1, left -> camera2, right -> camera3 (training rename_map)
The API wants joint deltas (<= 0.05 rad), so act() returns target - current, clipped.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import MAX_JOINT_DELTA
from rc_sdk.policy import Policy

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)  # docs/api.md
VIEW_TO_KEY = {
    "wrist": "observation.images.camera1",
    "left": "observation.images.camera2",
    "right": "observation.images.camera3",
}


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


class SmolVLAPolicyFT(Policy):
    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        source = weights_dir() / "policy"
        if not (source / "config.json").is_file():
            raise RuntimeError(f"{source}/config.json missing: export the checkpoint with cloud/modal_app.py")
        # cuda when judged; mps for local runs on Apple silicon; RC_DEVICE overrides.
        self.device = os.environ.get("RC_DEVICE") or (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"[smolvla_ft] loading {source} on {self.device}", flush=True)
        config = PreTrainedConfig.from_pretrained(str(source))
        config.device = self.device
        self.policy = SmolVLAPolicy.from_pretrained(str(source), config=config)
        self.policy.eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(source),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )
        self.policy.reset()
        self._episode: Any = None
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None
        print("[smolvla_ft] ready", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id, step = obs.get("episode_id"), obs.get("step")
        if self._memo is not None and self._memo[:2] == (episode_id, step):
            return self._memo[2]
        if episode_id != self._episode or step == 0:
            self._episode = episode_id
            self.policy.reset()
            # The runner adds each joint_delta to its COMMANDED target, which starts at HOME_Q;
            # measured joint_pos lags that target by ~0.1 s while moving (docs/api.md, "How actions move
            # the arm"). Track the target ourselves so deltas don't overshoot.
            self._target = list(HOME_Q)

        joints = [float(q) for q in obs["proprio"]["joint_pos"]]
        state = joints + [float(obs["proprio"].get("gripper", 1.0))]
        frame: dict[str, Any] = {
            "observation.state": torch.tensor(state, dtype=torch.float32),
            "task": obs["instruction"],
        }
        for view, key in VIEW_TO_KEY.items():
            frame[key] = _jpeg_chw(obs["images"][view])

        with torch.inference_mode():
            action = self.postprocess(self.policy.select_action(self.preprocess(frame)))
        if isinstance(action, dict):
            action = action["action"]
        vec = torch.as_tensor(action, dtype=torch.float32).detach().cpu().reshape(-1)[:7].tolist()
        if len(vec) < 7 or not np.isfinite(vec).all():
            vec = list(self._target) + [state[6]]  # hold on a bad output
        deltas = [max(-MAX_JOINT_DELTA, min(MAX_JOINT_DELTA, t - c)) for t, c in zip(vec[:6], self._target)]
        self._target = [c + d for c, d in zip(self._target, deltas)]
        out = {"type": "joint_delta", "values": deltas, "gripper": max(0.0, min(1.0, vec[6]))}
        self._memo = (episode_id, step, out)
        return out
