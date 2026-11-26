# GNN-DDQN V2X: Multi-Objective Reward and Online Fine-Tuning Results

**Run date:** 20 Oct 2026 · **Command:** `python online_finetune.py --rounds 6 --densities 20 40 60 --steps-per-chunk 100`
**Total fine-tuning time:** 6,487 s (≈ 1 h 48 min) on CPU · **Rounds accepted:** 6 / 6 (no rollbacks)

## 1. Summary

- **Energy fell sharply.** Average V2V transmit power dropped in every round, by 8–30% per round. At the same density it went from about 110–157 mW (pre-trained model) to about 42–45 mW after the six rounds, a reduction of about 60–73%.
- **Throughput stayed about the same within each round.** Measured on the same scenario before and after each round, the sum V2I rate changed between −2.4% and +5.1%. It improved at 40 and 60 vehicles in the first pass (+3.9%, +5.1%) and stayed within ±0.5% in the second pass, so the policy has largely converged.
- **Latency held.** Mean V2V packet delay stayed at about 7.5–12 ms, well inside the 100 ms budget.
- **Power policy became energy-aware.** The fine-tuned model now uses 23 dBm mainly when the deadline is close (time left < 0.05 s). When there is slack, it switches mostly to 5 dBm (probability 0.57–0.64, compared with 0.19–0.33 for the original model). See Section 4.
- **The trade-off:** comparing across rounds at the same density, the V2I rate at 20 and 40 vehicles ended about 12% lower than the pre-trained model's first evaluation. This is consistent with λ_energy = 0.2 pushing for lower power. These cross-round numbers come from different random scenarios (see Section 5).

## 2. Configuration

| Setting | Value |
|---|---|
| Reward weights (λ) | v2i 0.1 · v2v 0.9 · energy 0.2 · latency 1.0 · jitter 0.2 |
| Traffic stream | fixed schedule 20 → 40 → 60 → 20 → 40 → 60 vehicles |
| Steps per chunk | 100 (600 training steps total) |
| Learning rate | DDQN 5e-4, GraphSAGE 5e-4 (pre-training used 1e-2) |
| Updates | every 10 steps, max 5 mini-batches per step, batch 512 |
| Exploration ε | 0.05 (fixed) |
| Replay memory | 60,000 transitions (sliding window over recent chunks) |
| Evaluation | 30 test samples, same seed before and after each round |
| Rollback rule | reject if V2I rate drops > 3% or failure rate rises > 2 points |
| Starting weights | `weight/dqn_weights.h5`, `weight/GNN_weights.h5` (unchanged) |
| Output weights | `weight/finetune/dqn_weights.h5`, `weight/finetune/GNN_weights.h5` |

## 3. Per-round results (paired: same scenario before vs after)

![Before vs after each round](finetune_before_after.png)

| Round | Vehicles | V2I rate before → after | Δ | Avg V2V power (mW) before → after | Δ | Mean delay (ms) before → after | Time (s) |
|---|---|---|---|---|---|---|---|
| 1 | 20 | 190.57 → 186.01 | −2.4% | 157.5 → 124.3 | −21.1% | 7.65 → 8.47 | 233 |
| 2 | 40 | 161.46 → 167.76 | **+3.9%** | 116.9 → 92.0 | −21.3% | 8.98 → 7.53 | 2,457 |
| 3 | 60 | 102.43 → 107.66 | **+5.1%** | 110.2 → 77.6 | −29.6% | 12.17 → 11.48 | 1,453 |
| 4 | 20 | 166.97 → 166.95 | 0.0% | 58.2 → 42.1 | −27.7% | 8.83 → 9.81 | 193 |
| 5 | 40 | 141.55 → 141.29 | −0.2% | 49.6 → 45.5 | −8.2% | 10.31 → 10.29 | 631 |
| 6 | 60 | 130.33 → 129.64 | −0.5% | 45.8 → 42.3 | −7.6% | 8.96 → 9.07 | 1,521 |

V2I rate is the sum rate of the V2I links in bps/Hz. The V2V failure rate was 0.0 before and after every round (see Section 5).

### Training-reward breakdown (mean over all links and steps of each round)

| Round | Vehicles | Mean reward | Energy penalty | Latency penalty | Jitter penalty |
|---|---|---|---|---|---|
| 1 | 20 | 0.324 | 0.609 | 0.271 | 0.243 |
| 2 | 40 | 0.234 | 0.541 | 0.378 | 0.230 |
| 3 | 60 | 0.204 | 0.495 | 0.433 | 0.204 |
| 4 | 20 | 0.346 | 0.377 | 0.294 | 0.232 |
| 5 | 40 | 0.236 | 0.376 | 0.395 | 0.218 |
| 6 | 60 | 0.212 | 0.372 | 0.432 | 0.202 |

- **The energy penalty fell steadily** (0.61 → 0.37): the agent learned to choose lower power levels.
- **The latency penalty rises with density** (about 0.28 at 20, 0.39 at 40 and 0.43 at 60 vehicles), as expected with more contention.
- **Reward is higher at the same density in the second pass** (20 vehicles: 0.324 → 0.346; 40: 0.234 → 0.236; 60: 0.204 → 0.212). The agent kept its earlier learning instead of forgetting it.

### Same-density comparison across rounds (different random scenarios)

| Vehicles | First evaluation (pre-trained) | Final evaluation (fine-tuned) | V2I rate Δ | Power Δ |
|---|---|---|---|---|
| 20 | 190.6 bps/Hz · 157.5 mW | 167.0 bps/Hz · 42.1 mW | −12.4% | −73.3% |
| 40 | 161.5 bps/Hz · 116.9 mW | 141.3 bps/Hz · 45.5 mW | −12.5% | −61.0% |
| 60 | 102.4 bps/Hz · 110.2 mW | 129.6 bps/Hz · 42.3 mW | +26.6% | −61.6% |

## 4. Power-selection policy: original vs fine-tuned

These plots come from `agent.play()` at 20 vehicles. The original model's plot is the one in `结果图/GNN-DDQN.png`.

![Power selection comparison](power_selection_comparison.png)

| Time left for V2V packet | Original model | Fine-tuned model |
|---|---|---|
| Urgent (≤ 0.05 s) | 23 dBm with probability 0.76–0.82 | 23 dBm with probability 0.49–0.66 |
| Relaxed (≥ 0.07 s) | 10 dBm ≈ 0.33–0.41, 5 dBm ≈ 0.19–0.33, 23 dBm ≈ 0.26–0.47 | **5 dBm ≈ 0.57–0.64**, 10 dBm ≈ 0.27–0.34, 23 dBm ≈ 0.10 |

The fine-tuned agent saves energy by sending at low power when it has time to spare, and it still raises power when a packet's deadline is close. This is the behavior the energy term in the reward is meant to produce.

Distribution of time left (fine-tuned run): `finetuned_time_left_distribution.png`.

## 5. Limitations of this run

1. **The failure rate (0.0) and jitter (0.0 ms) were not really measured.** An evaluation of 30 samples covers only about 60 ms of simulated time. That is shorter than the 100 ms V2V deadline, so no packet can miss its deadline, and few links finish two packets, which is what the jitter measurement needs. The failure condition of the rollback rule therefore could not trigger in this run. The delay-spread column (about 8–12 ms, in `finetune_rounds.csv`) shows that delay does vary across links. For proper reliability and jitter numbers, re-run with `--eval-samples 200` (≈ 400 ms, the same length as `play()`).
2. **Comparisons across rounds use different random scenarios.** Only the before/after pairs within a round share a seed. The same-density table above mixes model change with scenario variance; the +26.6% at 60 vehicles is likely partly scenario luck.
3. **`play()` V2I rate / fail % with the fine-tuned weights were not saved.** Only the terminal showed them. To keep them, run `python main.py > results/play_finetuned.log`.
4. **The old baseline is not directly comparable.** `final_run.log` (original model, 20 games, 20 vehicles) gave a mean V2I rate of 170.69 and a fail rate of 0.0. It was run with the earlier code (before the neighbor-list fix and the new reward), so it is a reference only.

## 6. Comparison with the paper (Ji et al., arXiv:2407.06518v2)

The paper's numbers below are the exact values behind its Fig. 6 and Fig. 7, taken from the repository's `test/*.txt` files. The paper tests 100 random environments × 200 samples each. Our numbers come from a single seeded scenario × 30 samples, so a difference of a few percent is within the noise. Our own pre-trained model, which uses the same weights as the paper, lands 7–17% away from the paper's average depending on the scenario.

### 6.1 V2I rate (paper Fig. 6)

![Paper vs this work](paper_comparison_v2i_rate.png)

| Vehicles | Paper GNN-DDQN | Paper DQN | Paper Ashraf | Paper Random | Ours, pre-trained | **Ours, fine-tuned** | Fine-tuned vs paper GNN-DDQN |
|---|---|---|---|---|---|---|---|
| 20 | 177.5 | 169.1 | 161.5 | 131.5 | 190.6 | **167.0** | −6.0% |
| 40 | 144.5 | 138.2 | 124.8 | 91.7 | 161.5 | **141.3** | −2.2% |
| 60 | 123.9 | 115.4 | 91.8 | 63.5 | 102.4 | **129.6** | +4.6% |
| 80 | 99.1 | 89.3 | 64.0 | 44.1 | – | – | not tested |
| 100 | 78.1 | 71.1 | 44.1 | 21.6 | – | – | not tested |

**Reading:**
- **At 40 and 60 vehicles**, the fine-tuned model is about as good as the paper's GNN-DDQN (−2.2%, +4.6%) and better than the paper's DQN, Ashraf and Random baselines.
- **At 20 vehicles** it sits between the paper's GNN-DDQN and DQN. This is the cost of the energy term: the model now uses far less power, so it causes less interference but also delivers less V2V signal.
- **These differences are not statistically conclusive.** The paper's evaluation is about 660× larger than ours.

### 6.2 V2V success rate (paper Fig. 7)

| Vehicles | Paper GNN-DDQN | Paper DQN | Paper Ashraf | Paper Random | Ours |
|---|---|---|---|---|---|
| 20 | 97.8% | 97.2% | 96.4% | 92.6% | not measurable* |
| 40 | 97.3% | 96.8% | 95.7% | 92.4% | not measurable* |
| 60 | 96.9% | 96.1% | 95.1% | 90.9% | not measurable* |
| 80 | 96.0% | 95.4% | 93.6% | 88.2% | – |
| 100 | 94.5% | 94.1% | 91.7% | 84.2% | – |

\*Our 30-sample evaluation covers about 60 ms, shorter than the 100 ms deadline, so no packet could fail (see Section 5). This is the most important gap to close before claiming parity with the paper.

### 6.3 Power-selection strategy (paper Fig. 8)

Our "original pre-trained model" plot (Section 4, left) is the same as the paper's Fig. 8: the agent picks 23 dBm with probability ≈ 0.8 when time is short, and roughly equal shares when time is ample. After fine-tuning with the energy term, the agent picks 5 dBm with probability ≈ 0.6 and 23 dBm only ≈ 0.1 when time is ample. The paper says agents should *"select lower power levels to reduce interference"* when time allows (Sec. VI-D); the fine-tuned model follows that rule much more strongly.

### 6.4 What this work adds beyond the paper

| Aspect | Paper | This work |
|---|---|---|
| Reward (Eq. 21) | V2I rate, V2V outage, time penalty | + **energy** and **jitter / delay-spread** terms, each with its own λ |
| Energy consumption | Mentioned as a motivation (Sec. III-C), not optimised or reported | Optimised and measured: −60 to −73% average V2V power |
| Dynamic density | Model trained static; the paper notes that in its dynamic test the V2I rate *"cannot fully adapt to the changing environment"* (Sec. VI-E) | Periodic fine-tuning on 20/40/60-vehicle chunks with rollback guard, about 1 h 48 min, no retraining from scratch |
| Neighbor lists | Repository code reused the first game's neighbor lists | Fixed: each topology uses its own neighbors |

### 6.5 Differences in setup to keep in mind

- **λ_c:** the paper's Table I gives λ_c = 0.3, but the released code (and therefore the pre-trained weights and our runs) uses 0.1.
- **Densities:** the paper tests up to 100 vehicles; we fine-tuned and tested only 20/40/60.
- **Dynamic test not repeated:** the paper's Fig. 10–11 test, where vehicles join continuously, was not repeated with the fine-tuned model.

To make the comparison fully fair, run both models with the paper's protocol (`play()`, 200 samples, many games, at 20–100 vehicles). That would also give a real V2V success rate.

## 7. Files in this folder

| File | Contents |
|---|---|
| `RESULTS.md` | this report |
| `finetune_rounds.csv` | clean per-round data (the 2 smoke-test rows from the log removed) |
| `finetune_before_after.png` | V2I rate, power and delay before/after each round |
| `power_selection_comparison.png` | power-selection policy, original vs fine-tuned |
| `finetuned_time_left_distribution.png` | time-left histogram from the fine-tuned `play()` run |
| `paper_comparison_v2i_rate.png` | V2I rate vs vehicles: paper GNN-DDQN / DQN vs our pre-trained and fine-tuned models |

Raw log: `weight/finetune/finetune_log.csv` (rows with `global_step` 3 and 6 are from the short smoke test, which did no gradient updates).
