# mini-asyncsim

**What happens to a robot policy when the world doesn't wait for it to think?**

CSCI596 final project, Fall 2026. Hyeonho Oh, JooSeok Park.

A minimal re-implementation of asynchronous simulation from
[Robomimic_Async](https://github.com/LeeHakHo/Robomimic_Async), built on
[robomimic](https://github.com/ARISE-Initiative/robomimic) v0.5 and
[robosuite](https://github.com/ARISE-Initiative/robosuite) v1.5, and run on USC CARC.

![Square demo: sync, async repeat, async stop](docs/square_demo.gif)

*Square (peg insertion), Diffusion Policy, same initial state, no added latency.
Left to right: sync (succeeds), async repeat (fails), async stop (succeeds, slower).*

## Problem

Standard robot-learning benchmarks evaluate policies synchronously: the simulator
pauses while the policy computes its next action. On a real robot the world keeps
moving during inference, so synchronous evaluation does not measure the effect of
inference latency.

## Method: let the world keep moving

```
            sync                                     async
 obs ─► policy (world paused) ─► step        physics process: step ─ step ─ step ─ step   (fixed wall-clock rate)
 obs ─► policy (world paused) ─► step                           ▲ latest action    │ latest obs  (shared memory)
                                              policy process: ──┴── infer ─────────┴── infer ──
```

* `asyncsim/async_env.py`: the physics runs in a separate process and steps the
  robosuite env at a fixed wall-clock rate (20 Hz). The latest observation and
  action are exchanged through shared memory. Control messages go over a pipe.
* Behavior on a tick with no new action (`--hold`):
  * `repeat`: re-apply the last action.
  * `stop`: zero the arm command and keep the gripper command.
* `asyncsim/rollout.py`: `sync_rollout` and `async_rollout` use the same policy and
  the same added latency.
* Policies: BC (about 1 ms inference) and Diffusion Policy (about 135 ms inference on
  a CARC GPU), trained with robomimic on low-dim observations and proficient-human
  demos.
* Tasks:
  * Lift: pick up a cube. 400-tick episodes (20 s).
  * Square: fit a square nut onto a peg. 800-tick episodes (40 s).
* Sweep: {BC, DP} × {sync, async-repeat, async-stop} × extra latency
  {0, 100, 200, 400, 800 ms}, 50 rollouts per cell. Each of the 30 cells per task is
  one Slurm array task on CARC GPUs (`carc/sweep.slurm`).

## Results

Success rate (%) over 50 rollouts. Full numbers with 95% Wilson intervals and time
to success are in the summary files.

### Lift: latency changes the winner

![Lift results](docs/sweep.png)

Top row: success rate. Bottom row: median time to success (a point is missing when no
rollout succeeded). Left: BC. Right: Diffusion Policy.

| | |
|---|---|
| **100% → 2%** | Diffusion Policy, sync vs. async-repeat with no added latency. Its own inference takes ~135 ms. |
| **94%** | BC (~1 ms) keeps 94% with async-repeat up to +100 ms, then falls to 12% at +400 ms. |
| **98%** | With stopping, Diffusion Policy keeps 98% up to +200 ms, but takes 4–6× longer than sync. |

| extra latency      | 0 ms | 100 | 200 | 400 | 800 |
|--------------------|-----:|----:|----:|----:|----:|
| BC sync            |  86  |  86 |  86 |  86 |  86 |
| BC async-repeat    |  94  |  94 |  66 |  12 |   2 |
| BC async-stop      |  98  |  98 |  92 |  84 |   0 |
| DP sync            | 100  | 100 | 100 | 100 | 100 |
| DP async-repeat    |   2  |   0 |   2 |   0 |   0 |
| DP async-stop      |  98  |  98 |  98 |  28 |   0 |

[`docs/summary.csv`](docs/summary.csv)

![Lift demo: sync, async repeat, async stop](docs/lift_demo.gif)

*Lift, Diffusion Policy, same initial state, no added latency. Left to right: sync,
async repeat, async stop.*

### Square (peg insertion): almost no time to think

![Lift vs Square](docs/compare.png)

Top row: Lift. Bottom row: Square.

| | |
|---|---|
| **98% → 28%** | Diffusion Policy with stopping at +200 ms: Lift vs. Square. |
| **2%** | Diffusion Policy with repeat and no added latency, on both tasks. |
| **82% vs 46%** | On Square, Diffusion Policy succeeded more often with stopping than with sync. |

| extra latency      | 0 ms | 100 | 200 | 400 | 800 |
|--------------------|-----:|----:|----:|----:|----:|
| BC sync            |  32  |  30 |  32 |  32 |  32 |
| BC async-repeat    |  26  |  16 |   4 |   0 |   0 |
| BC async-stop      |  26  |  12 |   2 |   0 |   0 |
| DP sync            |  46  |  46 |  46 |  46 |  46 |
| DP async-repeat    |   2  |   0 |   0 |   0 |   0 |
| DP async-stop      |  82  |  82 |  28 |   0 |   0 |

[`docs/square/summary.csv`](docs/square/summary.csv), [`docs/square/sweep.png`](docs/square/sweep.png).
With stop on Square, DP median time to success is 22.3 s at 0 ms and 36.6 s at
+200 ms, against a 40 s limit. Sync success on Square is low for both policies.
Square checkpoints: BC epoch 700, DP epoch 1000.

## Takeaway

* Synchronous benchmarks rank Diffusion Policy first. Run in real time, the faster BC
  wins.
* When the robot repeats its last action while the policy runs: BC 94% vs. Diffusion
  Policy 2% on Lift. On peg insertion, even 200 ms is costly.
* Inference latency belongs in the evaluation.

## Videos

Same initial state, sync | async-repeat | async-stop:

* [`docs/videos/square_dp_lat0_side_by_side.mp4`](docs/videos/square_dp_lat0_side_by_side.mp4): Square, Diffusion Policy, no extra latency
* [`docs/videos/dp_lat0_side_by_side.mp4`](docs/videos/dp_lat0_side_by_side.mp4): Lift, Diffusion Policy, no extra latency
* [`docs/videos/dp_lat200_side_by_side.mp4`](docs/videos/dp_lat200_side_by_side.mp4): Lift, Diffusion Policy, +200 ms
* [`docs/videos/bc_lat200_side_by_side.mp4`](docs/videos/bc_lat200_side_by_side.mp4): Lift, BC, +200 ms
