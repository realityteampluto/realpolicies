"""Turn a lerobot-train `pretrained_model` folder into an offline /weights snapshot.

    python scripts/export_checkpoint.py SRC_PRETRAINED_MODEL OUT_DIR [--vlm-path PATH]

OUT_DIR/policy/    the checkpoint (config, model.safetensors, pre/post processors)
OUT_DIR/smolvlm2/  SmolVLM2 config + tokenizer/processor files (weights not needed: they are in model.safetensors)

Every reference to the SmolVLM2 hub id is rewritten to --vlm-path: `/weights/smolvlm2` for an upload
that judging mounts (the default), or OUT_DIR/smolvlm2 (absolute) for a local run.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_FILES = ["*.json", "*.txt", "*.jinja", "*.model", "README.md", "LICENSE*"]


def export(src: Path, out: Path, vlm_path: str | None) -> None:
    from huggingface_hub import snapshot_download

    if not (src / "config.json").is_file():
        raise SystemExit(f"{src} has no config.json")
    if (out / "policy").exists():
        shutil.rmtree(out / "policy")
    shutil.copytree(src, out / "policy")
    snapshot_download(VLM_ID, local_dir=out / "smolvlm2", allow_patterns=VLM_FILES)
    target = vlm_path or "/weights/smolvlm2"
    for f in (out / "policy").rglob("*.json"):
        text = f.read_text()
        if VLM_ID in text:
            f.write_text(text.replace(VLM_ID, target))
            print(f"patched {f.relative_to(out)} -> {target}")
    cfg_path = out / "policy" / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("load_vlm_weights"):
        cfg["load_vlm_weights"] = False  # backbone weights already live in model.safetensors
        cfg_path.write_text(json.dumps(cfg, indent=4))
        print("set load_vlm_weights=false")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--vlm-path", default=None)
    a = ap.parse_args()
    export(a.src, a.out, a.vlm_path)
