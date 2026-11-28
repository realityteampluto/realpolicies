"""Build a self-contained index.html for one local eval folder (local_evals/<run>-<step>/).

    python scripts/eval_page.py local_evals/smolvla-base-v1-005000

Reads journals/*.jsonl (task, seed, instruction, end result, force peaks) and lists videos/*.mp4.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path


def episode(j: Path) -> dict:
    rows = [json.loads(l) for l in j.open()]
    start = next(r for r in rows if r["type"] == "episode_start")
    reset = next(r for r in rows if r["type"] == "reset")
    end = next((r for r in rows if r["type"] == "episode_end"), None)
    steps = sum(1 for r in rows if r["type"] == "engine_response")
    peak = 0.0
    for r in rows:
        if r["type"] == "engine_response":
            peak = max(peak, r["response"].get("info", {}).get("safety_peaks", {}).get("tcp_force_n", 0.0))
    return {
        "name": j.stem, "task": start["task_id"], "seed": start["seed"], "steps": steps,
        "instruction": reset["response"]["observation"]["instruction"],
        "done": end is not None, "success": bool(end) and end.get("outcome") not in ("failed", None),
        "outcome": (end or {}).get("outcome"), "score": None, "force": round(peak),
        "act_s": round((end or {}).get("policy_seconds", 0), 1),
    }


def main(folder: Path) -> None:
    eps = [episode(j) for j in sorted((folder / "journals").glob("episode-*.jsonl"))]
    try:  # points come from the runner's final JSON, once the whole eval has finished
        scored = json.loads((folder / "results.json").read_text().strip().splitlines()[-1]).get("episodes", [])
        for e in eps:
            m = next((x for x in scored if x.get("task") == e["task"] and x.get("seed") == e["seed"]), None)
            if m: e["score"] = m.get("score", m.get("points"))
    except Exception:
        pass
    vids = {p.stem for p in (folder / "videos").glob("*.mp4")}
    title = folder.name
    tiles = {"bolt_to_tray": [], "bolt_and_nut_to_fixture": []}
    for e in eps:
        score = "running" if not e["done"] else ("success" if e["success"] else e["outcome"] or "ended") + (f" · {e['score']:.2f} pts" if e["score"] is not None else "")
        cls = "ok" if e["success"] else ("run" if not e["done"] else "bad")
        video = (f'<video controls muted playsinline preload="metadata" src="videos/{e["name"]}.mp4#t=0.1"></video>'
                 if e["name"] in vids else '<div class="pending">video renders after the eval</div>')
        warn = f'<span class="warn">peak hand force {e["force"]} N</span>' if e["force"] > 150 else ""
        tiles.setdefault(e["task"], []).append(
            f'<article class="tile">{video}<div class="meta"><span class="seed">seed {e["seed"]}</span>'
            f'<span class="pill {cls}">{score}</span><span>{e["steps"]} steps</span><span>{e["act_s"]} s of 90 s /act</span>{warn}</div>'
            f'<p class="instr">“{html.escape(e["instruction"])}”</p></article>')
    done = [e for e in eps if e["done"]]
    mean = sum((e["score"] or 0) for e in done) / len(done) if done else 0
    bands = "".join(
        f'<section class="band"><h2><code>{t}</code></h2><div class="grid">{"".join(v) or "<p>not started</p>"}</div></section>'
        for t, v in tiles.items())
    (folder / "index.html").write_text(f"""<title>Eval {html.escape(title)}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root {{ --bg:#f4f6f7; --surface:#fff; --fg:#17202a; --muted:#5a6671; --line:#dbe1e6; --ok:#1b7f4b; --ok-bg:#e1f3e8;
  --bad:#b4471b; --bad-bg:#fbe9e1; --run:#5a6671; --run-bg:#e8ecef; --warn:#8a5a00;
  font-family: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#111519; --surface:#192027; --fg:#e3e8ed;
  --muted:#95a1ac; --line:#2a333c; --ok:#6fd39b; --ok-bg:#163423; --bad:#f08a5d; --bad-bg:#3a2419; --run:#aab6c1;
  --run-bg:#242c34; --warn:#e8b54d; color-scheme: dark }} }}
:root[data-theme="dark"] {{ --bg:#111519; --surface:#192027; --fg:#e3e8ed; --muted:#95a1ac; --line:#2a333c; --ok:#6fd39b;
  --ok-bg:#163423; --bad:#f08a5d; --bad-bg:#3a2419; --run:#aab6c1; --run-bg:#242c34; --warn:#e8b54d; color-scheme: dark }}
body {{ background:var(--bg); color:var(--fg); font-size:15px; line-height:1.5; }}
.wrap {{ max-width:1280px; margin:0 auto; padding-block:32px 56px; padding-left:max(16px, env(safe-area-inset-left, 0px));
  padding-right:max(16px, env(safe-area-inset-right, 0px)); display:grid; gap:28px; }}
h1, h2 {{ margin:0; font-weight:600; }} h1 {{ font-size:1.6rem; }} h2 {{ font-size:1.1rem; }}
.sum {{ display:flex; flex-wrap:wrap; gap:6px 22px; color:var(--muted); font-variant-numeric:tabular-nums; }}
.sum b {{ color:var(--fg); }}
.band {{ display:grid; gap:12px; }}
.grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:14px; }}
.tile {{ background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:12px; display:grid; gap:8px; min-width:0; }}
video, .pending {{ width:100%; max-width:100%; aspect-ratio:1280/508; border-radius:6px; background:#000; display:block; }}
.pending {{ display:grid; place-items:center; color:#9aa5ae; background:var(--run-bg); }}
.meta {{ display:flex; flex-wrap:wrap; gap:6px 12px; align-items:center; font-size:13px; color:var(--muted); }}
.seed {{ font-family:ui-monospace, Menlo, monospace; color:var(--fg); }}
.pill {{ font-size:12px; padding:2px 8px; border-radius:999px; font-family:ui-monospace, Menlo, monospace; }}
.pill.ok {{ background:var(--ok-bg); color:var(--ok); }} .pill.bad {{ background:var(--bad-bg); color:var(--bad); }}
.pill.run {{ background:var(--run-bg); color:var(--run); }}
.warn {{ color:var(--warn); }}
.instr {{ margin:0; font-style:italic; font-size:14px; }}
p {{ margin:0; max-width:75ch; }}
@media (max-width:820px) {{ .grid {{ grid-template-columns:minmax(0, 1fr); }} }}
</style>
<div class="wrap">
<header style="display:grid;gap:10px">
<h1>{html.escape(title)} on the public tasks</h1>
<p style="color:var(--muted)">Local eval on a Mac: native MuJoCo engine, judged episode settings, SmolVLA on the Apple GPU. Each video is one 60 s try at 10 fps; the top row is the live wrist, left and right cameras, the bottom row the goal views.</p>
<div class="sum"><span><b>{len(done)}</b> of {len(eps)} episodes finished</span><span><b>{sum(e["success"] for e in done)}</b> successes</span><span>mean <b>{mean:.2f}</b> pts</span></div>
</header>
{bands}
<p style="color:var(--muted);font-size:13px">“Peak hand force” over 150 N would trigger a safety stop on the real arm; the simulator only records it. Videos replay the logged actions, so they match the scored run frame for frame.</p>
</div>
""")
    print(f"wrote {folder / 'index.html'}: {len(eps)} episodes, {len(vids)} videos")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
