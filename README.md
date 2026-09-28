# SwarmMaestro

Adaptive traffic-signal control at a single intersection, learned with DQN against
the [SUMO](https://eclipse.dev/sumo/) traffic simulator.

A DQN agent observes queue lengths and phase state every 5 simulated seconds and
decides whether to **keep** the current phase or **switch**. It is trained only on a
disjoint `train` demand profile and evaluated on four held-out traffic patterns it
has never seen.

---

## Results

Mean waiting time per vehicle, in seconds — **lower is better**.

DQN figures pool **3 independent training runs x 3 evaluation seeds (n=9)**. Each
training run is a separate 200-episode run from a different seed; the spread shown
includes training-run variance, which is the dominant source of uncertainty here.

| Profile | Static 30/30 | DQN (3 runs) | Best legal fixed program | DQN vs static | DQN vs best fixed |
|---|---|---|---|---|---|
| light   |  8.42 | **2.29 ± 0.12** | 2.37 (10/10) | −73% | **−3%** |
| heavy   | 29.58 | **3.82 ± 0.96** | 6.80 (40/20) | −87% | **−44%** |
| surge   | 43.37 | **5.69 ± 0.66** | 7.82 (10/10) | −87% | **−27%** |
| reversed| 28.37 | **6.48 ± 0.45** | 6.82 (10/10) | −77% | **−5%** |

### How to read this table

The honest headline is **not** "RL crushes the baseline". It's the last column.

- The **static 30/30** program in the original spec is trivially beatable and proves
  very little. A hand-tuned fixed program is several times better on every profile.
  Beating 30/30 is table stakes, not evidence.
- Against the **best fixed program that respects minimum green**, the DQN wins on
  average on all four profiles, but the margin is only substantial on `heavy` (−44%)
  and `surge` (−27%).
- On `light` and `reversed` the margin (−3%, −5%) is **inside training-run noise**.
  One of the three training runs fails the control bar on each of those two
  profiles (2.41 vs 2.37 on light; 6.90 vs 6.82 on reversed).
- `reversed` is the profile that matters most for credibility: it mirrors `heavy`
  exactly, same trips, window and RNG seed, with the axis imbalance flipped so
  east-west carries 78% of the load. Every other profile is north-south heavy, so
  passing all of them is equally consistent with a hardcoded "give north-south more
  green" constant — which is not adaptive control. Programs tuned to the
  north-south bias collapse on it (40/20 → 85.89s). The DQN degrades gracefully
  instead, which is the behaviour you want from an adaptive controller.

Full per-run data: [`analysis/multi_seed_summary.csv`](analysis/multi_seed_summary.csv).
Plots: `analysis/plots/`.

### Watch it adapt

```bash
python analysis/make_demo.py --dqn-dir runs/dqn/<run-id>
```

Writes `analysis/demo/dqn_surge.gif` and `dqn_reversed.gif` — the same
trained agent, greedy policy, headless SUMO. Queue bars are the exact 7-D
snapshot the agent sees, so the green visibly follows the queues.

This is the check that matters most, and it is worth reading the numbers rather
than just watching:

| | mean NS queue | mean EW queue | green share to NS | switches |
|---|---|---|---|---|
| surge (NS-heavy)     | 3.8 | 0.8 | **78%** | 80 |
| reversed (EW-heavy) | 0.6 | 5.8 | **49%** | 171 |

Reproduce with `python analysis/make_demo.py --dqn-dir runs/dqn/<run-id>`, which
writes [`analysis/demo/demo_stats.csv`](analysis/demo/demo_stats.csv). These are
TraCI-side policy statistics, so they are deliberately *not* in `summary.csv`,
which is sourced only from `tripinfo.xml` per §6.

On `surge` the agent gives north-south 78% of the green and switches 80 times.
Flip the demand and it hands the green over — NS drops to 49%, essentially a
dead split, and switch count more than doubles to 171 as it actively hunts the
larger queue. **A hardcoded NS-favouring constant cannot produce both rows.**
That is the adaptive claim, made falsifiable.

One subtlety visible in the data: `surge` gets 80 switches but 19 were *refused*
by the minimum-green interlock, and `reversed` has 89 refusals out of 171. The
agent frequently wants to switch sooner than a real signal legally can, and the
interlock holds it — which is exactly the behaviour §5.2 was written to produce.

---

## Setup

Requires **SUMO 1.27+** and **Python 3.10+**.

```bash
pip install -r requirements.txt
```

SUMO must be on `PATH` (`sumo` and `netconvert`), or set `SUMO_HOME`. On Windows the
default install lives in `C:\Program Files (x86)\Eclipse\Sumo\`.

> **Windows note: Smart App Control must be `Evaluation` (the default) or `Off`.**
> It must **not** be `On`/enforcement — that state blocks SUMO.
>
> The reason is the binaries, not the project. `sumo.exe` and `sumo-gui.exe` shipped
> by the Eclipse SUMO installer are **unsigned** (`Get-AuthenticodeSignature` returns
> `NotSigned`). Smart App Control enforces a signature-or-reputation requirement, so
> in enforcement mode it refuses to launch them.
>
> | state | read from | effect on SUMO |
> |---|---|---|
> | `0` | `Off` | runs |
> | `1` | **`Evaluation` (default)** | **runs normally**, logs 3077 events for the unsigned binaries |
> | `2` | `On` (enforcement) | **`sumo.exe` / `sumo-gui.exe` blocked** — verified 2026-09-28 |
>
> The 3077 / 3118 entries in
> `Microsoft-Windows-CodeIntegrity/Operational` are therefore ambiguous on their own:
> a 3077 that appears *with no* 3118 is Evaluation logging and is harmless; a 3118
> "Smart App Control Block" means the file genuinely was blocked and SUMO will not
> start. Check for 3118, or simply run `sumo -v`.
>
> If SUMO is blocked:
>
> ```powershell
> # elevated PowerShell
> Get-MpComputerStatus | Select-Object SmartAppControlState
> sumo -v            # "Error: No network file" means it ran; "An Application Control
>                    #  policy has blocked this file" means it did not
> Set-MpPreference -EnableSmartAppControl Evaluation   # or Off
> Restart-Computer
> ```
>
> Two caveats learned the hard way:
>
> - There is **no per-app exclusion** in Smart App Control. It is all-or-nothing;
>   per-path rules belong to AppLocker/WDAC, a different mechanism. If you need SAC
>   enforcement plus SUMO, run SUMO under WSL instead.
> - `HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy\VerifiedAndReputablePolicyState`
>   was observed **disagreeing** with `Get-MpComputerStatus` during this investigation
>   (registry said `1`, Defender said `On`, and files were being blocked). Trust
>   `Get-MpComputerStatus` and an actual execution attempt over that registry value.

---

## Usage

```bash
# Train the DQN agent (200 episodes, ~10 min)
python training/train_dqn.py --episodes 200

# Train a second/third run for variance --seed is the base seed;
# each episode derives its own demand seed as seed*1000 + episode
python training/train_dqn.py --episodes 200 --seed 1
python training/train_dqn.py --episodes 200 --seed 2

# Evaluate: static vs DQN on light/heavy/surge/reversed, 3 seeds
python evaluation/evaluate.py --dqn-dir runs/dqn/<run-id> --seeds 0 1 2

# The bar to beat: sweep fixed-time splits, keep the best legal one per profile
# splits are NS/WS seconds and any split with a phase under the 10s min green
# is rejected as illegal; 30/30 is always included as the mandated reference
python evaluation/fixed_time_control.py --splits 10/10 20/20 40/20 50/10 --seeds 0 1 2

# Pool several training runs into one honest summary, then plot
python analysis/aggregate_seeds.py --summary runs/evaluation/<a>/summary.csv \
    runs/evaluation/<b>/summary.csv runs/evaluation/<c>/summary.csv \
    --out analysis/multi_seed_summary.csv
python analysis/plot_results.py --summary analysis/multi_seed_summary.csv
```

Run the standalone simulation without the agent:

```bash
sumo -c sumo/simulation.sumocfg
sumo-gui -c sumo/simulation.sumocfg
```

### Tests

```bash
python -m pytest -q
```

---

## Layout

```
architecture.md      full design spec, risks, and acceptance criteria
configs/
  sumo.yaml          TLS phases, min green 10s, 5s decision interval, demand profiles
  dqn.yaml           network, optimizer, epsilon decay, training profile
sumo/                net/edge/rou generators, baked network, sumocfg
env/traci_env.py     TraCI lifecycle, 7-D state, reward, min-green interlock
agent/               tabular + DQN agents
training/            train_tabular.py, train_dqn.py
evaluation/          evaluate.py, fixed_time_control.py
analysis/            aggregate_seeds.py, plot_results.py, make_demo.py
tests/               33 tests, incl. min-green interlock regression
```

---

## Two findings worth keeping

Both of these produced results that looked convincing and were not real. They are
written up in `architecture.md` §3.6, §5.2, §5.5 and §12 because the failure modes
are easy to repeat.

**1. A benchmark that can't tell RL from a hardcoded constant is worse than no
benchmark.** The original spec asserted that the 5-second decision interval
enforced minimum green. It doesn't — a switch was legal on every decision. The
first trained DQN learned to alternate `101010…`, switching on 359 of 360
decisions. Mean delay at a fixed-time signal is dominated by red-wait time (≈
cycle/2), so the fastest legal policy simply minimised the cycle. A hand-written
5s/5s program then *beat* the trained agent, 1.72s vs 1.77s. The fix was an explicit
`min_green_seconds` interlock (10s): the action space stays frozen, illegal switches
are refused as a real controller would refuse them, and the 7-D state already
carries elapsed-phase-time so the agent can learn to hold a green open through a
surge.

**2. Raw MSE was the wrong progress metric for this reward.** The converged
per-step reward is ≈ −10.2 (mean over the last 20 episodes of the three reported
runs) and `gamma` is 0.99, so the discounted horizon is 100 steps and the analytic
Q for a stationary policy is ≈ −10.2 / 0.01 ≈ **−1019**. MSE on targets that
magnitude sits in the thousands no matter how well the network fits, so a healthy
run shows a large, non-monotone loss. Measured across the three reported runs
(TensorBoard `agent/loss`):

| run | first non-zero loss | last | peak | final `mean_q` | return ep0 → ep199 |
|---|---|---|---|---|---|
| `204534` | 990 | 1057 | 1378 | −624 | −7,811 → −3,598 (53.9%) |
| `211222` | 1100 | 1220 | 1391 | −652 | −8,706 → −3,462 (60.2%) |
| `212208` | 1219 | 1006 | 1492 | −653 | −8,077 → −3,715 (54.0%) |

`agent/mean_q` descends smoothly but is **not** strictly monotonic (≈49 upward
toward-zero moves per run) and settles around **−650**, which is ~36% short of the
analytic −1019. That gap is expected — the estimate is taken under a still-changing
policy — but it does mean `mean_q` should be read as "getting closer, and in the
right units", not as a converging-to-truth trace.

`loss / mean(Q²)` is the signal that actually separates scaling from divergence. It
is flat at **≈ 3.0e-3** (medians 3.04e-3, 2.98e-3, 2.99e-3; final values 2.9e-3,
2.4e-3) on the two runs that log it. Note `204534` predates the metric and has no
`agent/relative_error` tag, so "across every run" would be wrong. TensorBoard
carries it as `agent/relative_error`.

---

## Limitations

Read this section before quoting any number on this page.

**Results**
- **Not every training run wins.** Worst-of-three runs lose to the control bar on
  `light` (2.41 vs 2.37) and `reversed` (6.90 vs 6.82). The average wins on all
  four profiles; individual runs do not all win.
- **Training-run variance dominates evaluation variance.** Up to **1.06s** spread
  between training runs of the *same* configuration on `heavy`, against **0.16s**
  within a run. Only `heavy` (−44%) and `surge` (−27%) are outside that noise;
  `light` (−3%) and `reversed` (−5%) are not. Any single-run figure is optimistic.
- **`mean_q` does not converge to the analytic value.** It settles near −650
  against an analytic −1019, a ~36% gap, and is not monotonic. Read it as "moving
  in the right direction and in the right units", not as a converging trace.
- **`agent/relative_error` exists on only 2 of the 3 reported runs** — `204534`
  predates the metric. Any "across all runs" statement about it is unsupported.

**Scope**
- **One intersection**, synthetic grid network. No network-wide coordination.
- **No yellow/inter-green phase.** The 7-D state reserves a slot for emergency
  vehicles but it is gated off. The `simulation.sumocfg` warning about the missing
  yellow phase is expected, not a bug.
- **Observation is coarse.** State is 4 queue counts, current phase, elapsed time
  in that phase, and an emergency flag. No vehicle-level detail, no upstream
  look-ahead, no arrival-rate estimate.
- **The reward is pure cost** (`-Δwait - λΣqueue`). Nothing explicitly rewards
  throughput, so the agent is optimising the metric it is measured on and nothing
  wider.
- **The tabular Q-learning arm was dropped** after it lost to the fixed-time
  control on `light` and `surge`; its coarse state discretisation cannot represent
  holding a phase open. Code retained, see `architecture.md` §10.

**Environment**
- **Windows needs Smart App Control at `Evaluation` or `Off`.** In `On`/enforcement
  the unsigned SUMO binaries are blocked and nothing runs. See the Windows note
  above.
- **The committed GIFs do not reproduce byte-for-byte** in this environment —
  regeneration produced files ~10% larger from an identical deterministic greedy
  rollout, implying a matplotlib/Pillow version difference. Regenerate on the
  target machine if the demos are being submitted.

**What is not claimed**
- **No claim of "error free" or "bug free".** Every documented figure was
  re-derived from a committed artefact and matches, and all 33 tests pass including
  a real-SUMO end-to-end test — but that is absence of *known* defects, not absence
  of defects. The two results in [Two findings worth keeping](#two-findings-worth-keeping)
  were both strong-looking and both wrong; that is the standing risk, not a
  historical anecdote.

---

## Future enhancements

None of these are required to train, to learn, or to reproduce any result on this
page. The first two are deferred because they would invalidate the trained models
and the frozen 7-D state / `{keep, switch}` interface, so the cost is re-validating
v1.0, not editing a file. Full rationale in `architecture.md` §10.

| Enhancement | Why deferred |
|---|---|
| **Yellow / inter-green phase** | Binary actions become three, and the minimum-green interlock is *defined over green*, so it has no meaning during yellow. Invalidates all three models. |
| **Multi-intersection scaling** | One agent per intersection gives no coordination benefit; one agent over N grows state to 4N and the action space to N. Also needs a multi-intersection fixed-time control, or there is no bar to beat — the §3.6 mistake repeated. |
| **Emergency-vehicle priority** | Cheapest of these — state dim 6 already exists. But the reward is pure cost, so preemption needs a reward redesign, and preemption conflicts with the minimum-green interlock: it would have to break a green early. |
| **Tabular Q-learning, finer buckets** | No interface consequence; the coarseness is the cause of its loss. Deferred because the DQN already clears the bar, so improving a worse arm is low value. |
| **Double DQN / Dueling / PER** | Code was written, tested, then removed. With two actions Dueling's advantage stream has little to separate, and a valid 3-seed sweep (~3h) would produce differences likely smaller than the 1.06s training-run spread. See `architecture.md` §5.5. |
| Vehicle rerouting actions, toll/sensor modelling, live dashboard | Listed in the original spec; no analysis attached. |

If any of these become a hard requirement — for example a rubric that names Dueling
or PER — the reinstatement path is documented: start from `DQNAgent`, add one flag
at a time, and keep the vanilla arm as an in-repo control.
