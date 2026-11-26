# Assignment Report: Multi-Objective Reward and Online Fine-Tuning for GNN-DDQN V2X Resource Allocation

**Base paper:** M. Ji et al., "Graph Neural Networks and Deep Reinforcement Learning Based Resource Allocation for V2X Communications," arXiv:2407.06518v2.
**Status:** implementation complete; first experiments done; final evaluation in progress.

## 1. Objectives

1. Extend the paper's reward (Eq. 21) into a **multi-objective reward** with weights (λ) for V2I throughput, V2V reliability, **energy**, **latency** and **jitter**.
2. Address the limitation stated in the paper (Sec. VI-E): the model is trained in a static environment and *"cannot fully adapt to the changing environment."* Our approach is an **online / periodic fine-tuning** mechanism that adapts the pre-trained DDQN and GraphSAGE to changing vehicle density without retraining from scratch.

## 2. Work completed

| Component | What was implemented | File |
|---|---|---|
| Multi-objective reward | r = λ_v2i·R_V2I + λ_v2v·R_V2V − λ_E·P_energy − λ_L·P_latency − λ_J·P_jitter. Energy is the normalised linear transmit power. Jitter combines each link's packet-delay variation (RFC 3550 estimator) with the delay spread across links. Setting λ_E = λ_J = 0 recovers the paper's Eq. 21 exactly (verified). | `Environment.py` |
| QoS measurement | Packet delay, jitter, delay spread, transmit energy and average power are recorded during testing | `Environment.py` |
| Online fine-tuning | Loads the pre-trained weights and fine-tunes on a stream of traffic chunks of varying density, with a small learning rate (5e-4 vs 1e-2), few updates per step, low exploration, a sliding-window replay memory to limit forgetting, and an automatic rollback when performance degrades | `online_finetune.py` |
| Fair evaluation tool | Tests any model on identical seeded scenarios with the paper's protocol (200 samples per environment) | `compare_models.py` |
| Bug fix | The released code reused the first game's neighbour lists in every later game; each topology now uses its own neighbours | `agent.py` |

## 3. Preliminary results

### 3.1 Fine-tuning experiment (λ_energy = 0.2; 6 rounds over 20 → 40 → 60 vehicles; about 1 h 48 min)

All 6 rounds were accepted. Within each round, the policy was evaluated on the same scenario before and after training (short evaluation of 30 samples):

| Round | Vehicles | V2I rate before → after | Avg V2V power before → after |
|---|---|---|---|
| 1 | 20 | 190.6 → 186.0 | 157.5 → 124.3 mW |
| 2 | 40 | 161.5 → 167.8 | 116.9 → 92.0 mW |
| 3 | 60 | 102.4 → 107.7 | 110.2 → 77.6 mW |
| 4 | 20 | 167.0 → 167.0 | 58.2 → 42.1 mW |
| 5 | 40 | 141.6 → 141.3 | 49.6 → 45.5 mW |
| 6 | 60 | 130.3 → 129.6 | 45.8 → 42.3 mW |

- **Adaptation without retraining from scratch works.** Throughput held or improved at 40/60 vehicles.
- **Average V2V transmit power fell by 60–73%** at the same density.
- **The learned power policy shifted.** At ample time-left the agent chooses 5 dBm with probability ≈ 0.6 (vs ≈ 0.2–0.3 for the paper's model) and 23 dBm only ≈ 0.1. It still uses 23 dBm when the deadline is close. See `power_selection_comparison.png`.

### 3.2 First paper-protocol check (200 samples, identical seed, 20 vehicles)

| Metric | Paper model (reproduced) | Fine-tuned, λ_energy = 0.2 |
|---|---|---|
| V2I rate (bps/Hz) | 191.6 | 213.5 (+11%) |
| Avg V2V power | 170 mW | 84 mW (−50%) |
| V2V success rate | 95.1% | 83.2% (−12 points) |
| Mean V2V delay | 16.3 ms | 25.8 ms |

**Finding:** with λ_energy = 0.2 the agent trades V2V reliability for energy savings. The short 30-sample evaluation used during fine-tuning (≈60 ms simulated, below the 100 ms deadline) could not detect packet failures, so the rollback guard did not catch this. This is a single scenario, so it is an indication rather than a final result.

### 3.3 Reference: paper results (exact values from the repository, `test/*.txt`)

| Vehicles | Paper GNN-DDQN V2I | Paper DQN V2I | Paper GNN-DDQN V2V success |
|---|---|---|---|
| 20 | 177.5 | 169.1 | 97.8% |
| 40 | 144.5 | 138.2 | 97.3% |
| 60 | 123.9 | 115.4 | 96.9% |

## 4. Current step and next steps

1. **Corrective fine-tuning (running):** λ_energy reduced to 0.05, evaluation lengthened to 100 samples (≈200 ms, so failures are measured), and the rollback threshold tightened to a 1-point rise in V2V failure.
2. **Fair comparison (running):** paper model vs the fine-tuned model at 20/40/60 vehicles, 5 seeded environments × 200 samples each, measuring V2I rate, V2V success, energy, delay and jitter.
3. **Goal:** V2V success equal to the paper model's, with lower energy, giving a clear energy/reliability trade-off curve over λ_energy.
4. **Later:** extend to 80/100 vehicles and repeat the paper's dynamic-density test (Fig. 10–11) with the fine-tuned model.

## 5. Files

`results/RESULTS.md` (detailed results and paper comparison), `results/finetune_rounds.csv`, `results/*.png`, `online_finetune.py`, `compare_models.py`.
