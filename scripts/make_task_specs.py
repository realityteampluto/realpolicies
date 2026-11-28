"""Write N diverse Reality Check-style task specs (text + structured goals) to JSONL.

    python scripts/make_task_specs.py data/task_specs.jsonl --n 1000 --seed 0

Grammar follows contestants/RULES.md: parts named by kind, size or position (never colour/material);
1 or 2 placements; unordered ("and") or ordered ("then"). Seats: the tray (anything), each bolt's own
hole, each nut's own hex pocket. Start poses, layout and clutter placement are left open
(`open_parameters`); `scene` lists the parts that must exist and any same-kind distractor that makes
a size/position reference meaningful.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

BOLTS = {"M16x50": 16, "M24x70": 24, "M30x100": 30}
NUTS = {"M24": 24, "M30": 30, "M36": 36}
WASHERS = {"M33": 33}
CLUTTER = ["M12 nut", "M16 nut", "M20 nut", "M12 washer", "M16 washer", "M20 washer"]

VERB_PICK = ["Pick up", "Take", "Grab", "Get"]
VERB_PLACE_TRAY = ["put it in the tray", "place it in the tray", "drop it into the tray", "set it down in the tray",
                   "leave it in the tray", "move it to the tray"]
DIRECT_TRAY = ["Put {p} in the tray", "Place {p} in the tray", "Drop {p} into the tray", "Move {p} to the tray",
               "Set {p} down in the tray", "Carry {p} over to the tray", "Put {p} into the tray"]
DIRECT_HOLE = ["Insert {p} into the hole that matches its size", "Put {p} in its matching hole",
               "Seat {p} in the hole that matches its size", "Insert {p} into its hole",
               "Stand {p} head-up in its matching hole", "Place {p} in the round hole that fits it"]
DIRECT_POCKET = ["Seat {p} in the hex pocket that matches its size", "Put {p} in its matching hex pocket",
                 "Place {p} in the hex pocket that fits it", "Seat {p} in its hex pocket",
                 "Drop {p} flat into its matching hex pocket", "Set {p} into the hexagonal pocket that matches it"]
JOIN_UNORDERED = [" and ", ", and ", ". Also, ", ". "]
JOIN_ORDERED = [", then ", ". After that, ", ", and then ", ". Once that is done, ", ". Then "]
SIZE_WORDS = {("bolt", "small"): ["smaller", "shorter", "smallest", "shortest", "thinner"],
              ("bolt", "large"): ["larger", "longer", "largest", "longest", "thicker"],
              ("nut", "small"): ["smaller", "smallest"], ("nut", "large"): ["larger", "largest", "bigger", "biggest"]}
POS_WORDS = ["nearer the tray", "farther from the tray", "closer to the robot", "farther from the robot",
             "on the left", "on the right"]


def refer(rng: random.Random, kind: str, size: str, scene: list[tuple[str, str]]) -> tuple[str, str, str | None]:
    """How to name (kind, size) so it is unambiguous among the kit parts in `scene` (clutter does not count)."""
    table = {"bolt": BOLTS, "nut": NUTS, "washer": WASHERS}[kind]
    same = [sz for k, sz in scene if k == kind]
    if len(same) == 1:
        return f"the {kind}", "plain", None
    rank = sorted(same, key=lambda sz: table[sz]).index(size)
    if rng.random() < 0.25:  # position reference: valid only if the layout makes it unique
        pos = rng.choice(POS_WORDS)
        return f"the {kind} {pos}", "position", f"{kind} {size} must be the only {kind} {pos}"
    if len(same) == 2:
        word = rng.choice(SIZE_WORDS[(kind, "small" if rank == 0 else "large")])
        word = word.replace("est", "er")
        return rng.choice([f"the {word} {kind}", f"the {word} of the two {kind}s"]), "size", None
    if rank in (0, len(same) - 1):
        word = rng.choice([w for w in SIZE_WORDS[(kind, "small" if rank == 0 else "large")] if w.endswith("est")])
        return f"the {word} {kind}", "size", None
    return f"the middle-sized {kind}", "size", None


def clause(rng: random.Random, ref: str, seat: str) -> str:
    if seat == "tray":
        if rng.random() < 0.35:
            return f"{rng.choice(VERB_PICK)} {ref} and {rng.choice(VERB_PLACE_TRAY)}"
        return rng.choice(DIRECT_TRAY).format(p=ref)
    if seat == "hole":
        return rng.choice(DIRECT_HOLE).format(p=ref)
    return rng.choice(DIRECT_POCKET).format(p=ref)


def seat_for(rng: random.Random, kind: str) -> str:
    if kind == "washer":
        return "tray"
    return rng.choice(["tray", "hole" if kind == "bolt" else "hex_pocket"])


def make(rng: random.Random, idx: int) -> dict:
    n_place = rng.choices([1, 2], weights=[5, 5])[0]
    every = [("bolt", s) for s in BOLTS] + [("nut", s) for s in NUTS] + [("washer", s) for s in WASHERS]
    weights = [3, 3, 3, 3, 3, 3, 2]
    targets = []
    while len(targets) < n_place:
        t = rng.choices(every, weights=weights)[0]
        if t not in targets:
            targets.append(t)
    scene = list(targets)
    for kind, _ in targets:  # same-kind distractors make the reference matter (and include decoys)
        table = {"bolt": BOLTS, "nut": NUTS, "washer": WASHERS}[kind]
        for sz in rng.sample(list(table), k=rng.randint(0, len(table) - 1)):
            if (kind, sz) not in scene:
                scene.append((kind, sz))
    goals, clauses = [], []
    used_refs: set[str] = set()
    for kind, size in targets:
        for _ in range(20):  # two goals must never be named the same way
            ref, mode, constraint = refer(rng, kind, size, scene)
            if ref not in used_refs:
                break
        used_refs.add(ref)
        seat = seat_for(rng, kind)
        seat_id = "tray" if seat == "tray" else f"{seat}_{size.split('x')[0].lower()}"
        goals.append({"part": f"{kind} {size}", "referred_as": ref, "reference": mode, "seat": seat_id,
                      "constraint": constraint})
        clauses.append(clause(rng, ref, seat))
    ordered = n_place == 2 and rng.random() < 0.4
    text = clauses[0]
    if n_place == 2:
        joiner = rng.choice(JOIN_ORDERED if ordered else JOIN_UNORDERED)
        second = clauses[1]
        second = second[0].upper() + second[1:] if joiner.endswith(". ") else second[0].lower() + second[1:]
        text += joiner + second
    text += "."
    n_clutter = rng.choice([0, 0, 1, 2])
    return {
        "id": f"task-{idx:04d}",
        "instruction": text,
        "placements": n_place,
        "ordered": ordered,
        "goals": [{k: v for k, v in g.items() if k != "constraint"} for g in goals],
        "scene": {"required_parts": sorted(f"{k} {s}" for k, s in scene), "clutter": rng.sample(CLUTTER, n_clutter)},
        "constraints": [g["constraint"] for g in goals if g["constraint"]],
        "open_parameters": ["start pose of every part (lying / leaning / standing on head / on a flat)",
                            "part xy and yaw on the table", "fixture pose", "room, lighting, camera jitter",
                            "clutter placement"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen, rows, idx = set(), [], 0
    while len(rows) < a.n:
        t = make(rng, len(rows))
        if t["instruction"] in seen:
            continue
        seen.add(t["instruction"])
        rows.append(t)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats = {"tasks": len(rows), "two_placements": sum(r["placements"] == 2 for r in rows),
             "ordered": sum(r["ordered"] for r in rows),
             "size_refs": sum(any(g["reference"] == "size" for g in r["goals"]) for r in rows),
             "position_refs": sum(any(g["reference"] == "position" for g in r["goals"]) for r in rows),
             "placements_per_part": {p: sum(g["part"] == p for r in rows for g in r["goals"])
                                     for p in [f"bolt {b}" for b in BOLTS] + [f"nut {n}" for n in NUTS] + ["washer M33"]},
             "placements_per_seat": {}}
    for r in rows:
        for g in r["goals"]:
            stats["placements_per_seat"][g["seat"]] = stats["placements_per_seat"].get(g["seat"], 0) + 1
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
