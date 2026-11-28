# Patches to code we do not own

| Patch | Applies to | What | Where it is used |
|---|---|---|---|
| `engine_floor_tunneling_fix.patch` | contestant pack `engine/` (bundle `60b22ac`), `rc_engine/tasks/fixture.py` | Tray-floor collider extended 40 mm below the table (`FLOOR_COLLIDER_DEPTH_MM`). The 4 mm slab let a dropped 5 mm washer tunnel through at the 5 ms physics step (57 of 288 test drops; 0 of 288 after). Visible geometry unchanged. | Modal volume `rc-experiments:/contestants-60b22ac-floorfix/engine` (`GEN_ENGINE` in `cloud/modal_app.py`) |

The teamblue multi-goal fix (`policy/classical.py`, identity compare in `pick_part`) is committed upstream on
branch `datagen-multigoal-idfix` of `nikolageorgiev2000/teamblue` (commit `10ed738`, on top of `16f0bd8`).

Apply the engine patch to a fresh pack: `cd <bundle>/engine && git apply <repo>/sim/patches/engine_floor_tunneling_fix.patch`
(or `patch -p1 <` if the bundle is not a git checkout).
