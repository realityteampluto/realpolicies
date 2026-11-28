"""Write sim/packs/widen-v1: extra tabletop tasks (engine --task-packs) and a wider scene profile (profile "eval").

Tasks stay within what the scripted generator expert (teamblue v3) can do: pick any part it sees and put it in the
tray, or seat the M30 nut in the M30 hex pocket. Phrasings follow the public pools' style (kind, size; no colour).
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "packs" / "widen-v1"
A = [0.72, -0.22]        # bolt_to_tray spawn square (12x12 cm)
L, R, N = [0.70, -0.15], [0.70, -0.34], [0.87, -0.07]  # bolt_and_nut_to_fixture regions
SMALL_NUTS = [{"part": f"nut_m{s}"} for s in (12, 16, 20)]
SMALL_WASHERS = [{"part": f"washer_m{s}"} for s in (12, 16, 20)]
BOLT_POSES = {"bolt_m16x50": {"lying": 7, "leaning": 3},
              "bolt_m24x70": {"lying": 2, "leaning": 1, "standing": 1},
              "bolt_m30x100": {"lying": 2, "leaning": 1, "standing": 1}}


def tray_pool(noun):
    return [f"Pick up the {noun} and place it in the tray.", f"Put the {noun} in the tray.",
            f"Move the {noun} to the tray.", f"Place the {noun} in the tray.",
            f"Pick up the {noun} and put it in the tray.", f"Drop the {noun} into the tray.",
            f"Set the {noun} down in the tray.", f"Carry the {noun} over to the tray."]


def part(pid, kit, xy, jitter=(0.045, 0.028), yaw_jitter=30, pose=None):
    sp = {"xy": list(xy), "jitter": list(jitter), "yaw_deg": 0, "yaw_jitter_deg": yaw_jitter}
    if pose:
        sp["pose"] = pose
    return {"id": pid, "part": kit, "spawn": sp}


def task(tid, desc, **kw):
    return {"task_id": tid, "kind": "tabletop", "visibility": "public", "description": desc, "ordered": False, **kw}


tasks = []
tasks.append(task("w_bolt_sizes_tray", "One bolt of any kit size (M16x50, M24x70, M30x100) into the tray.",
    clutter=SMALL_NUTS,
    variants=[{"instructions": tray_pool("bolt"),
               "parts": [part("bolt", b, A, (0.06, 0.06), 180, BOLT_POSES[b])],
               "goals": [{"part": "bolt", "seat": "tray"}]} for b in BOLT_POSES]))

def size_pair(small, large, noun, small_words, large_words, poses=None, regions=(L, R), jitter=(0.045, 0.028)):
    poses = poses or {}
    out = []
    for goal, decoy, words in (("small", "large", small_words), ("large", "small", large_words)):
        pool = []
        for w in words:
            pool += [f"Put the {w} {noun} in the tray.", f"Pick up the {w} {noun} and place it in the tray.",
                     f"Move the {w} {noun} to the tray.", f"Place the {w} of the two {noun}s in the tray."]
        for a, b in (regions, regions[::-1]):  # both layouts, so position never tells the sizes apart
            out.append({"instructions": pool,
                        "parts": [part("small", small, a, jitter, pose=poses.get(small)), part("large", large, b, jitter, pose=poses.get(large))],
                        "goals": [{"part": goal, "seat": "tray"}], "decoys": [{"part": decoy, "not_in": ["tray"]}]})
    return out

WIDE = ([0.72, -0.11], [0.72, -0.37])  # the M24/M30 pair is too long for the task-2 regions
for suffix, small, large, kw in (("16_24", "bolt_m16x50", "bolt_m24x70", {}),
                                 ("24_30", "bolt_m24x70", "bolt_m30x100", {"regions": WIDE, "jitter": (0.04, 0.015)})):
    tasks.append(task(f"w_two_bolts_tray_{suffix}", "Two bolts of different sizes; the named one (by size) into the tray, "
        "the other stays out.", clutter=SMALL_NUTS,
        variants=size_pair(small, large, "bolt", ["smaller", "shorter"], ["larger", "longer"],
                           {"bolt_m16x50": {"lying": 7, "leaning": 3}}, **kw)))

tasks.append(task("w_nut_tray", "One nut of any kit size (M24, M30, M36) into the tray, lying flat or standing on a flat.",
    clutter=SMALL_WASHERS,
    variants=[{"instructions": tray_pool("nut"), "parts": [part("nut", n, A, (0.06, 0.06), 30, {"lying": 7, "on_edge": 3})],
               "goals": [{"part": "nut", "seat": "tray"}]} for n in ("nut_m24", "nut_m30", "nut_m36")]))

tasks.append(task("w_two_nuts_tray", "Two nuts (M24 and M36); the named one (by size) into the tray, the other stays out. No clutter: "
    "small clutter would be the smallest nut-like part.",
    variants=size_pair("nut_m24", "nut_m36", "nut", ["smaller"], ["larger", "bigger"])))

hex_pool = ["Seat the nut in the hex pocket that matches its size.", "Put the nut in its matching hex pocket.",
            "Place the nut in the hex pocket that matches its size.", "Seat the nut in its matching hex pocket.",
            "Put the nut in the hex pocket that fits it."]
tasks.append(task("w_nut_hex_m30", "The M30 nut into the 51 mm hex pocket; bolts on the table are distractors.",
    clutter=SMALL_WASHERS, instructions=hex_pool,
    parts=[part("nut", "nut_m30", N, (0.03, 0.04), 30, {"lying": 7, "on_edge": 3}),
           part("bolt_a", "bolt_m16x50", L), part("bolt_b", "bolt_m24x70", R)],
    goals=[{"part": "nut", "seat": "hex_m30"}],
    decoys=[{"part": "bolt_a", "not_in": ["bore_m16", "bore_m24", "bore_m30"]},
            {"part": "bolt_b", "not_in": ["bore_m16", "bore_m24", "bore_m30"]}]))

two_tray = ["Put the bolt in the tray, then put the nut in the tray.", "Place the bolt in the tray and put the nut in the tray.",
            "Put the nut in the tray, then put the bolt in the tray.", "Move the bolt to the tray, then move the nut to the tray.",
            "Pick up the nut and put it in the tray, then put the bolt in the tray."]
tasks.append(task("w_bolt_and_nut_tray", "A bolt and a nut, both into the tray (either order).", clutter=SMALL_WASHERS,
    variants=[{"instructions": two_tray, "parts": [part("bolt", b, R, pose=BOLT_POSES[b]), part("nut", n, N, (0.03, 0.04))],
               "goals": [{"part": "bolt", "seat": "tray"}, {"part": "nut", "seat": "tray"}]}
              for b, n in (("bolt_m16x50", "nut_m30"), ("bolt_m30x100", "nut_m24"), ("bolt_m24x70", "nut_m36"))]))

hex_tray = ["Seat the nut in the hex pocket that matches its size, then put the bolt in the tray.",
            "Put the nut in its matching hex pocket and the bolt in the tray.",
            "Put the bolt in the tray, then seat the nut in its matching hex pocket.",
            "Place the bolt in the tray and seat the nut in the hex pocket that matches its size."]
tasks.append(task("w_nut_hex_bolt_tray", "The M30 nut into its hex pocket and a bolt into the tray (either order).",
    clutter=SMALL_WASHERS,
    variants=[{"instructions": hex_tray, "parts": [part("bolt", b, R, pose=BOLT_POSES[b]),
                                                   part("nut", "nut_m30", N, (0.03, 0.04), 30, {"lying": 7, "on_edge": 3})],
               "goals": [{"part": "bolt", "seat": "tray"}, {"part": "nut", "seat": "hex_m30"}]}
              for b in ("bolt_m16x50", "bolt_m30x100")]))

tasks.append(task("w_washer_tray_decoy", "The M33 washer into the tray with a bolt on the table that must stay out of the tray.",
    clutter=SMALL_NUTS, spawn_swap=True, instructions=tray_pool("washer"),
    parts=[part("washer", "washer_m33", L), part("bolt", "bolt_m24x70", R)],
    goals=[{"part": "washer", "seat": "tray"}], decoys=[{"part": "bolt", "not_in": ["tray"]}]))

profile = {
    "profile": "eval",
    "light": {"azimuth_deg": 60, "elevation_deg": [45, 85], "intensity": [0.7, 1.3], "kelvin": [4000, 7500],
              "ambient": [0.8, 1.2]},
    "table_tint": 0.1, "fixture_shade": 0.1, "part_shade": 0.08,
    "camera_jitter": {"pos_m": 0.03, "rot_deg": 3.0},
    "sky_rotation": True,
    "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
    "fixture_pose": {"xy_m": 0.06, "yaw_deg": 30},
    "clutter": {"max": 3, "touching": False},
    "notes": "Wider than public.json (judged runs vary some scenes beyond the public ranges). Our own guess, not the organizers' eval profile.",
}

OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("*.json"):
    old.unlink()
for t in tasks:
    (OUT / f"{t['task_id']}.json").write_text(json.dumps(t, indent=1) + "\n")
(OUT / "profiles").mkdir(exist_ok=True)
(OUT / "profiles" / "eval.json").write_text(json.dumps(profile, indent=1) + "\n")
print("wrote", len(tasks), "tasks to", OUT)
