# Experiments

Public-task scores are local practice runs (judged episode settings, seeds 0-3, 2 tasks x 4 = 8 repetitions).

| run | what | engine | bolt_to_tray | bolt_and_nut_to_fixture | notes |
|---|---|---|---|---|---|
| example | starter linear policy | f864e36 (native Mac) | 0.00 | 0.00 | /act p50 5 ms |
| smolvla-base-v1 @5K | SmolVLA fine-tuned on the 90 real demos, old wrapper | f864e36 | 0.00 | 0.00 | 4/8 force peaks >600 N (wrapper diffed measured joints) |
| smolvla-base-v1 @10K | same, target-tracking wrapper | f864e36 | 0.00 | 0.00 | peak 196 N; no clamps |
| smolvla-base-v1 @15K | same | f864e36 | 0.00 | 0.00 | 0 safety notices; open-loop on real frames 3-6x better than hold-still |
| ext pi0.5 v1_sft | FHL-08 PR #1 + king1atilade weights (Modal L40S) | f864e36 | 0.00 | 0.00 | wild motion, 1,050-1,180 N every repetition |
| teamblue v3 | classical: regex parser + colour vision + MuJoCo IK | 60b22ac (updated, safety stop on) | **101.13** | 2.90 | 4/4 tray; nut seated 1/4; no bolt-into-hole skill; public mean 52.01 |
| scripted_demo (ours) | true-pose top-down grasp, washer seed 1 | f864e36 | 96.47 (1 rep) | - | not yet checked against the new safety limits |

Findings
- Real-only SmolVLA learns the real demos but scores 0 in the simulator: real-to-sim gap, single-object fixed-prompt data, no goal images.
- Goal images (3 finished-scene views) come with every step in the simulator and as real photos in the real-arm final; the next model takes them as 3 extra image inputs.
- Data plan: official-engine demos with goal images and the engine's instructions (scripts/gen_sim_demos.py), task specs in data/task_specs_1000.jsonl.
