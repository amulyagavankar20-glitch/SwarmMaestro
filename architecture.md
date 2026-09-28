# SwarmMaestro — Architecture Document

## 1. Overview

SwarmMaestro is a reinforcement-learning-based traffic control system built on a simulated digital twin of a city. A **Manager Agent** observes live traffic conditions and controls signal phases at a defined set of intersections, trained progressively through three tiers: a **static fixed-timing baseline**, a **tabular Q-learning agent** (debugging oracle + comparison point), and a **DQN agent** (main event). The system runs inside **SUMO**, with **1,000+ background vehicles** generating realistic traffic pressure.

### 1.1 Problem Statement

Static, fixed-timing traffic signals do not adapt to real-time congestion. SwarmMaestro addresses this by training a control policy through simulation, validated against a fixed-timing baseline and a tabular Q-learning baseline before any claim of DQN superiority is made.

### 1.2 Why three tiers, not just DQN

Going straight from a Gym wrapper to a neural-net agent means debugging two unknowns at once — is the environment wrong, or is the network wrong? Tabular Q-learning on a discretized state is the cheap, interpretable middle step: if it learns and beats the baseline, the environment/reward/wrapper are proven correct, and any problem with DQN afterward is isolated to the network itself. Tabular is retained as **baseline #2** in the final comparison, not discarded once DQN exists.

DQN's own justification stands separately: once state includes continuous, less-aggressively-discretized features, a Q-table stops scaling, and a network generalizes across similar states instead of requiring an exact match. This is why DQN uses a **vectorized state with continuous features**, not the discretized buckets tabular relies on — the two agents deliberately consume different state encodings suited to their own method.

### 1.3 Single-intersection topology (scaling decision)

v1.0 targets **one intersection**. When scaling to multiple intersections (v1.2+), the architecture is: **one independent DQN per intersection**, each with local observations only, no inter-agent communication. Composition happens via a `MultiIntersectionEnv` that runs N independent env/agent pairs against the same shared SUMO instance. This is still single-agent RL repeated N times — not centralized joint control, and not multi-agent RL with coordination (that stays explicit future work).

### 1.4 Non-Goals

- Not a real-world deployment system.
- Not multi-agent RL (no inter-intersection communication or joint policy).
- Not full-fidelity real-city modeling — network/demand are synthetic or a small OSM extract.

---

## 2. High-Level Architecture

```mermaid
flowchart TB
    subgraph Setup["Static setup (once)"]
        NET["Road network<br/>.net.xml"]
        ROU["Demand / routes<br/>.rou.xml"]
        CFG["configs/*.yaml"]
    end

    subgraph Sim["SUMO simulation"]
        VEH["1,000+ background vehicles"]
        JUNC["Controlled intersection(s)"]
    end

    subgraph Twin["Digital twin (state store)"]
        STATE["Queue lengths, signal phase,<br/>elapsed phase time"]
    end

    subgraph Reward["Reward module"]
        RFN["Computed from twin state deltas"]
    end

    subgraph Agent["Manager agent"]
        TAB["Tabular Q-learning<br/>(discretized state)"]
        POLICY["DQN policy network<br/>(vectorized, continuous state)"]
        TARGET["DQN target network"]
        BUFFER["Replay buffer"]
    end

    subgraph Output["Output"]
        CURVE["Reward curves (tabular + DQN)"]
        COMPARE["3-way: static vs tabular vs DQN"]
        GUI["SUMO-GUI live view"]
    end

    Setup --> Sim
    Sim -- TraCI --> Twin
    Twin --> Reward
    Twin -- state --> TAB
    Twin -- state --> POLICY
    TAB -- action --> Sim
    POLICY -- action --> Sim
    Reward -- reward --> TAB
    Reward -- reward --> BUFFER
    BUFFER -- sampled batch --> POLICY
    POLICY -- periodic weight copy --> TARGET
    TARGET -- stable Q-targets --> POLICY
    Sim --> Output
    Agent --> Output
```

---

## 3. Component Breakdown

### 3.1 Simulation Layer (SUMO)
Simulates all vehicles, road geometry, and signal infrastructure. Owns ground-truth state. Runs in three modes: **static baseline**, **tabular agent**, **DQN agent**.

### 3.2 Digital Twin (State Store)
Refreshed via TraCI. Structures raw output into: per-lane queue length, signal phase, elapsed phase time. Read-only — makes no decisions.

### 3.3 Reward Module
Computes reward from **twin state deltas**, not published directly by the simulation (Sim exposes state; reward is derived from it downstream — see §4).

### 3.4 Manager Agent — two implementations
- **Tabular Q-learning**: discretized state, Q-table, ε-greedy. Debugging oracle + baseline #2.
    - **DQN**: vectorized continuous state, policy network, target network, replay buffer. Main event; PER/Double/Dueling were a planned v1.1 direction that was dropped, see §5.5.

### 3.5 Environment Wrapper
Gymnasium-style (`reset()`/`step()`) around TraCI — shared by both agent tiers, with a discretization step applied only for the tabular agent's state.

### 3.6 Baseline Controller
Fixed-timing program, concretely defined: **60-second cycle, 50/50 phase split** (30s/30s), no adaptive logic. Evaluated on the **same seeds and demand profiles** as both learned agents — a baseline that isn't tested under identical conditions isn't a fair comparison.

**The 30s/30s program is not a sufficient comparator, and beating it proves nothing on its own.** It is defined here as a fixed reference point, not as the bar. Under this project's demand profiles a hand-tuned fixed program is several times better on every profile (heavy: 6.80s at 40/20 vs 29.58s at 30/30). A learned agent is only meaningful if it beats **the best fixed program whose phases respect the minimum green** (§5.2).

That control is produced by `evaluation/fixed_time_control.py`, which regenerates the network per split and sweeps 10/10, 20/20, 30/30, 40/20 and 50/10, rejecting any split with a phase shorter than the minimum green. Current bars: light 2.37s (10/10), heavy 6.80s (40/20), surge 7.82s (10/10), reversed 6.82s (10/10).

### 3.7 Logging & Output
Per-run metrics parsed from **SUMO's `tripinfo.xml`** output (not training logs — see §5 evaluation protocol), written to CSV, plotted via `matplotlib`. TensorBoard tracks training-time signals (loss, Q-values, epsilon) live during DQN training. SUMO-GUI provides visual playback.

---

## 4. End-to-End Sequence (One Decision Step)

Cadence: 1 TraCI step = 1 simulated second; **5 TraCI steps = 1 agent decision** (5-second decision interval). Note that the decision interval does *not* enforce minimum green — that is a separate interlock, see §5.2.

```mermaid
sequenceDiagram
    participant Sim as SUMO (via TraCI)
    participant Twin as Digital Twin
    participant Rwd as Reward Module
    participant Agent as Manager Agent

    loop 5 TraCI steps (1 decision interval)
        Sim->>Sim: Advance 1 sim-second
    end
    Sim->>Twin: Query raw state (queues, phase, elapsed time)
    Twin->>Rwd: State snapshot
    Rwd->>Rwd: Compute r_t from state delta (see §5.4)
    Twin->>Agent: Vectorized/discretized state s_t
    Rwd->>Agent: Reward r_t
    Agent->>Agent: Select action (eps-greedy)
    Agent->>Sim: Apply action a_t (keep / switch phase)
    Agent->>Agent: (DQN only) store transition, sample batch, gradient step
    Agent->>Agent: (DQN only) every K decisions, sync target <- policy
```

---

## 5. Agent Design Details

### 5.1 State Vector (frozen interface — 7 dimensions)
| Index | Feature | Normalization |
|---|---|---|
| 0–3 | Queue length, one per incoming lane | `÷ 20, clipped to [0,1]` |
| 4 | Current phase | one-hot / discretized bucket for tabular |
| 5 | Elapsed time in current phase | `÷ 60s, clipped to [0,1]` |
| 6 | Reserved (emergency-vehicle flag) | binary — **gated off in v1.0**, default 0 |

State dimensionality is a frozen interface: changing it invalidates saved models (same reason the action space is locked in §5.2). The emergency flag is reserved but inactive until v1.3, so enabling it later is additive, not a retrain-from-scratch break.

### 5.2 Action Space (frozen interface)
`{0: keep current phase, 1: switch to next phase}` — two actions only. "Extend" was removed: with a fixed 5-second decision interval, extend and keep are identical, just differently labeled.

**Minimum green is an interlock, not a consequence of the decision interval.** An earlier revision of this document claimed the 5s decision interval enforced minimum green. That is false, and the claim was disproved experimentally: the first trained DQN switched on 359 of 360 decisions, alternating `101010…`, because a switch was legal on every single decision. Mean delay at a fixed-time signal is dominated by red-wait time (≈ cycle/2), so the fastest legal policy simply minimised the cycle. A hand-written fixed 5s/5s program then *beat* the trained agent (1.72s vs 1.77s on heavy), meaning the benchmark could not distinguish reinforcement learning from a hardcoded constant.

The fix keeps the action space frozen and constrains the action instead:

- `traffic_light.min_green_seconds` (default **10s**) in `configs/sumo.yaml`.
- A switch requested before the current phase has served that long is **refused**, exactly as a real controller refuses it. Reported as `info["switch_blocked"]`.
- Every phase must therefore last ≥ 10s. The agent may still switch adaptively every 2 decisions, and the 7-D state already carries elapsed time in the current phase (§5.1 index 5) so it can learn to hold a green open.
- The baked 30s/30s static baseline already satisfies it, so the passive arm is unaffected.

Pinned by `tests/test_min_green.py`, including the always-switch policy that reproduces the original flicker.

### 5.3 Network Architecture
`Dense(128, ReLU) → Dense(128, ReLU) → Dense(num_actions, linear)`. Final choice recorded once here; do not re-litigate width/depth per experiment — tune via `configs/dqn.yaml` if revisited.

### 5.4 Reward Function (v1.0, locked)
```
r_t = -(Δ cumulative waiting time across approaches) - λ * (sum of queue lengths)
λ = 0.25   # config: reward.lambda_queue
```
Travel-time and emergency-response terms are **config-gated, default off** — adding them later is a v1.1/v1.3 experiment via config, not a formula rewrite.

### 5.5 DQN Stability Mechanisms
- Experience replay (breaks temporal correlation)
- Target network, synced every K decisions (config: `agent.target_sync_interval`)
- Epsilon decay: start 1.0 → floor 0.05
- **Raw MSE is not a progress signal on this reward and must not be read as one.** The converged per-step reward is ≈ −10.2 and `gamma` is 0.99, so the discounted horizon is 100 steps and the analytic Q for a stationary policy is ≈ −1019. MSE on targets of that magnitude sits in the thousands no matter how well the network fits. Across the three reported runs, `agent/loss` runs 990→1057, 1100→1220 and 1219→1006 (peaks 1378 / 1391 / 1492) while episode return improves 53.9% / 60.2% / 54.0% — it looks exactly like divergence. `agent/mean_q` descends to −624 / −652 / −653 but is not strictly monotonic (~49 upward moves per run) and sits ~36% short of the analytic value, which is expected under a still-changing policy. Log `agent/relative_error` = `loss / mean(Q²)`, flat at ≈ 3.0e-3 (medians 3.04e-3, 2.98e-3, 2.99e-3), and that is the signal that actually separates scaling from divergence. The earliest reported run predates this metric and has no such tag. See §12.
- **Double DQN, Dueling DQN, Huber loss and Prioritized Experience Replay are future enhancements, deliberately not implemented.** They were prototyped and unit-tested, then removed, because none of them is an ingredient the learning process needs: DQN in `agent/dqn_agent.py` trains and learns without them, and every result in §11 comes from that agent alone. Removing them cost 18 tests and one file. The reasoning behind the decision to keep them out:
  - **The expected gain is small for this problem.** Dueling's advantage stream exists to separate actions in a large action space; this intersection has exactly two actions (`keep`, `switch`), so there is little for it to disentangle.
  - **The state is already near-tabular.** Four normalised queue counts, a scalar phase and an elapsed scalar make the problem close to a lookup table, which is the regime where vanilla DQN already captures most of the available signal.
  - **A valid measurement is expensive and probably unrankable.** Three seeds x 200 episodes across four arms is roughly 3 hours, and §6 measures up to 1.06s of spread *between training runs of the same configuration*. Any difference the ablations produce is likely to sit inside that spread, so the result would be four numbers that look precise and mean nothing — the same class of error as the two already documented in §12.
  - **Shipping unmeasured code is its own liability.** A reader who finds Dueling wired into the training path reasonably assumes it was measured and helps. It was neither.

  If these are wanted later, the value is in the *comparison*, not the individual technique: PER and Double DQN are the two most likely to move a real number, because both attack sample efficiency and target overestimation rather than representation. Reinstating them should start from `DQNAgent` and add one flag at a time, with the vanilla arm kept as an in-repo control.

---

## 6. Evaluation Protocol

Evaluation is **separate from training** and must satisfy all of the following, or a result is not reportable:

- **Greedy policy only**: ε = 0 at evaluation time — training-time exploration reward is never cited as a result.
- **Held-out demand profiles**: light / heavy / surge / reversed, none seen during training. Training uses a separate disjoint `train` profile.
- **`reversed` is mandatory**: it mirrors `heavy` exactly (same trips, window and RNG seed) with the axis imbalance flipped, so east-west carries 78% of the load. Every other profile is north-south heavy, so passing all of them is equally consistent with a fixed "give north-south more green" constant, which is not adaptive control. On `reversed` the north-south-tuned programs collapse (40/20 → 85.89s), so an axis bias is exposed immediately.
- **≥ 3 random seeds per condition**, reporting **mean ± std**, not a single run.
- **≥ 3 independent training runs.** Evaluation-seed variance is *not* training-run variance, and the latter is far larger: on heavy it reaches 1.06s against an evaluation spread of 0.16s. A result quoted from one training run is optimistic, and one run in three fails the control bar on both `light` and `reversed`.
- **Metrics sourced only from parsed `tripinfo.xml`** post-run — never from training-loop logs.
- **Compared against the fixed-time control**, not merely the static baseline (§3.6).
- **Two-way comparison** in v1.0 as built: static baseline vs. DQN. The tabular agent was dropped after measurement; see §10.

This protects against the most common failure mode in this kind of project: a policy that looks good only because it overfit the exact training traffic pattern. It also protects against a subtler one, which this project hit twice — a benchmark that cannot tell reinforcement learning from a hardcoded constant (§5.2), and a metric that cannot tell healthy value scaling from divergence (§5.5).

---

## 7. Tech Stack

| Layer | Tool | Reasoning |
|---|---|---|
| Traffic simulation | SUMO | Mature, free, handles 1,000+ vehicles natively |
| Sim ↔ agent bridge | TraCI (Python) | Standard live read/write interface |
| Tabular agent | Python + NumPy | Debugging oracle, cheap baseline #2 |
| DQN implementation | Python + PyTorch | Standard, flexible for custom RL loops |
| Training monitoring | **TensorBoard** | Live tracking of loss, Q-values, epsilon during DQN training |
| Testing | **pytest** | Unit tests for env wrapper, reward function, replay buffer |
| Environment wrapper | Custom Gymnasium-style wrapper | Decouples agent logic from TraCI |
| Config | YAML (`configs/*.yaml`) | Reproducible, versionable hyperparameters |
| Logging | `pandas` (parses `tripinfo.xml`) | Portable, plot-ready |
| Visualization | `matplotlib`, SUMO-GUI | No custom map needed |
| Network/demand data | `netedit`, `randomTrips.py`, or small OSM extract | Controlled congestion scenarios |

No LLM, LangChain, or LangGraph anywhere in this system.

---

## 8. Interface Contracts

### 8.1 Environment API
```
reset(seed: int, demand_profile: str) -> state
step(action: int) -> (next_state, reward, done, info)
# One step() call = one full 5-second decision interval (5 internal TraCI steps)
```

### 8.2 Agent ABC
```
select_action(state) -> int
update(transition) -> None   # no-op for static baseline
save(path) -> None
load(path) -> None
```

### 8.3 Metrics CSV Schema
`episode, step, wait_time, queue_length, reward, seed, demand_profile, agent_type`

### 8.4 Run Directory Layout
```
runs/<agent_type>/<timestamp>/
├── cfg_snapshot.yaml      # exact config used, copied at run start
├── model/                 # saved weights (DQN only)
├── tripinfo.xml           # raw SUMO output
├── metrics.csv            # parsed, per §8.3 schema
└── tensorboard/           # DQN training curves
```

---

## 9. Repository Structure

As built, not as originally sketched. The original listing was flat and omitted
the `common/`, `analysis/` and per-profile route files that the code actually uses.

```
swarmmaestro/
├── sumo/
│   ├── network.net.xml          # baked 4-way intersection, 1 tlLogic "center"
│   ├── tls.logic.xml            # 30s/30s program the static arm runs
│   ├── routes_<profile>.rou.xml # generated per profile: train/light/heavy/surge/reversed
│   ├── generate_demand.py       # profile definitions
│   └── simulation.sumocfg       # standalone config, for sumo-gui
├── configs/
│   ├── sumo.yaml                # TLS, min green 10s, 5s decision, 7-D state
│   ├── dqn.yaml                 # network, optimizer, epsilon, training profile
│   ├── reward.yaml
│   └── tabular.yaml
├── env/
│   └── traci_env.py             # SUMO subprocess + min-green interlock
├── digital_twin/
│   └── state_builder.py         # 4 halting counts -> 7-D state
├── reward/
│   └── reward_fn.py
├── agent/
│   ├── agent_abc.py
│   ├── dqn_agent.py             # the agent; trains and learns on its own
│   ├── tabular_agent.py         # dropped from evaluation, see section 10
│   └── replay_buffer.py
├── training/
│   ├── train_dqn.py             # --seed
│   ├── train_tabular.py
│   └── baseline_run.py
├── evaluation/
│   ├── evaluate.py              # enforces section 6
│   └── fixed_time_control.py    # the actual bar, see section 3.6
├── analysis/
│   ├── aggregate_seeds.py       # pools several training runs
│   ├── plot_results.py
│   └── make_demo.py             # headless GIF renderer
├── common/
│   ├── config.py, run.py, traci_access.py, tripinfo.py
├── tests/                       # 33 tests, incl. 1 real-TraCI end-to-end
├── architecture.md
└── README.md
```

Run artifacts land in `runs/` and plots in `analysis/plots/`; both are
regenerated every run and are gitignored.
├── runs/
│   └── (per §8.4 layout)
├── analysis/
│   ├── aggregate_seeds.py
│   ├── plot_results.py
│   └── make_demo.py
└── architecture.md
```

---

## 10. Mandatory vs. Optional Components

**Mandatory (v1.0):**
- SUMO network, 1 controlled intersection
- 1,000+ background vehicles
- Static baseline (60s cycle, 50/50 split) — defined as a fixed reference point, **not** as the bar; see §3.6
- Fixed-time control sweep (best legal split per profile) — **added during build**, see §3.6
- Minimum-green interlock — **added during build**, see §5.2
- `reversed` demand profile — **added during build**, see §6
- DQN agent (policy net, target net, replay buffer)
- Reward function per §5.4 (wait time + queue length only)
- Evaluation protocol per §6

**Dropped from v1.0 after measurement:** the tabular Q-learning agent. It was built, trained and evaluated, and it did clear the original §11 gate (it beat the 30/30 static baseline, e.g. 13.60s vs 43.37s on surge). It then failed against the *fixed-time control* bar that §3.6 now requires: it won on heavy (3.14s vs 6.80s) but lost on light (3.05s vs 2.37s) and lost badly on surge (13.60s vs 7.82s). The cause is its coarse state discretisation — `elapsed_buckets` of [0, 0.33, 0.66, 1.0] over a 60s normalisation cannot represent "hold this green open through a surge", which is precisely what the surge profile demands. Training code remains in `training/train_tabular.py` and `agent/tabular_agent.py`; only the evaluation arm was removed. If reinstated, it needs finer elapsed/queue buckets before it is worth reporting.

**Future enhancements (not implemented, and not required for anything in §11):**
- Double DQN, Dueling DQN, PER — **removed from the codebase, see §5.5 for why.** The wording here used to be "not optional wishlist", which was wrong twice over: they are not needed to train or to learn, and they are not small.

**Deferred items, with the reason each was deferred.** These were considered and
set aside deliberately, not overlooked. The binding constraint in every case is
that the first two invalidate the trained models, and §6 demands that a result be
beaten by a control before it counts — so re-validating is most of the work.

- **Yellow / inter-green phase.** The cost is not "add a phase". The action space
  is binary (`keep`, `switch`) and the phase set has two members; a yellow phase
  makes it three, changes the transition structure, and requires the agent to
  decide when to *enter* it. It also breaks the minimum-green interlock, which is
  defined over green and has no meaning during yellow. All three trained models
  would be invalid and v1.0 would have to be re-validated from scratch against a
  control bar that also has to be rebuilt with yellow. Deferred as
  freeze-violating (§5.1).
- **Multi-intersection scaling.** Per-intersection state is 4 queues + phase +
  elapsed + emergency. Either one agent per intersection, which is N independent
  copies and yields no coordination benefit, or one agent over N intersections,
  which grows state to 4N and the action space to N, invalidating every model
  again. It also needs a rewritten SUMO network and, critically, a
  *multi-intersection fixed-time control* — without it there is no bar, which is
  exactly the §3.6 mistake. Inter-agent communication is out of scope below.
  Deferred as freeze-violating.
- **Emergency-vehicle priority.** The cheapest of these — state dim 6 already
  exists and is hardcoded `0`. But the reward is currently pure cost
  (`-Δwait - λΣqueue`), so preemption needs a *reward redesign*, and preemption
  also conflicts with the minimum-green interlock: you'd have to break a green
  early. Additive in interface terms, not in results terms. Deferred until a
  preemption policy and its reward are specified.
- **Tabular Q-learning with finer buckets.** The only one with no interface
  consequence. The arm was dropped because its coarse discretisation (`elapsed`
  buckets of [0, 0.33, 0.66, 1.0] over a 60 s normalisation) cannot represent
  "hold this green open through a surge", which is what the `surge` profile
  demands. Finer buckets target that failure directly. Deferred because the DQN
  already clears the control bar, so improving an arm that was dropped for being
  worse has low value; the comparison it buys is a nice-to-have.

**Optional / later iterations (no analysis attached; listed in the original spec):**
- Vehicle rerouting actions
- Toll booths / road sensors
- Live web dashboard beyond SUMO-GUI + matplotlib

Explicitly out of scope: multi-agent RL with inter-agent communication.

---

## 11. Build Sequence

1. SUMO network standalone (no agent) — confirm simulation runs
2. TraCI connection + digital twin snapshot (read-only)
3. Static baseline captured — locked comparison point (60s/50-50, all seeds/profiles)
4. Gymnasium-style environment wrapper around TraCI
5. **Tabular agent trained on the 1 intersection — must beat static before DQN work begins** — *done; the arm was later dropped from evaluation, see §10*
6. DQN agent implemented and trained on the same intersection — *done*
7. Full evaluation protocol (§6) run — *done, as a two-way comparison plus the §3.6 fixed-time control*
8. ~~v1.1: Double DQN / Dueling DQN / PER ablations~~ — *prototyped, then removed as future enhancements; see §5.5. Not required to train or learn.*
9. (Optional) Emergency vehicle scenario, multi-intersection scaling
10. Final plots, README, demo capture — *all three done*

**Added during the build, not in the original sequence:** the minimum-green interlock (§5.2), the fixed-time control sweep (§3.6), the `reversed` demand profile (§6), and the scale-free loss metric (§5.5). Each exists because a first implementation produced a result that looked strong and was not real.

---

## 12. Risks

| Risk | Mitigation |
|---|---|
| Q-value divergence during DQN training | Lower learning rate; check target-sync cadence isn't too infrequent. **Do not diagnose from raw loss** — on this reward MSE rises in healthy runs purely because Q values scale up. Use `agent/relative_error` = `loss / mean(Q²)`, which is flat at ≈ 2.9e-3 when healthy and rises when genuinely diverging (§5.5). |
| Phase flickering (agent switches every decision) | **Not** mitigated by the 5s decision interval, as an earlier revision of this document claimed — that belief is what produced a degenerate `101010…` policy that a hardcoded 5s/5s program beat. Mitigated by the explicit `min_green_seconds` interlock (§5.2), pinned by `tests/test_min_green.py`. |
| Flat/no learning curve | Print raw state snapshots to check the state is actually informative before assuming the agent is broken |
| Baseline looks artificially weak or strong | Confirm baseline runs on identical seeds/profiles as learned agents (§3.6, §6). The mandated 30/30 program *is* weak; compare against the fixed-time control (§3.6), not just the static baseline. |
| An agent that only learned one axis's preference | Every demand profile being axis-imbalanced the same way hides this. `reversed` exists to expose it (§6). |
