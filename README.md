# guardFT: Guarded Online Fine-Tuning and Multi-Objective Reward for GNN-DDQN V2X Resource Allocation

Extension of the code released with M. Ji et al., *"Graph Neural Networks and Deep Reinforcement Learning Based Resource Allocation for V2X Communications"* (arXiv:2407.06518; original code: https://github.com/qiongwu86/GNN-and-DRL-Based-Resource-Allocation-for-V2X-Communications).

## What this adds

1. **Multi-objective reward** (`Environment.py`):
   `r = λ_v2i·R_V2I + λ_v2v·R_V2V − λ_E·P_energy − λ_L·P_latency − λ_J·P_jitter`.
   Energy is the normalised linear transmit power. Jitter combines per-link delay variation (RFC 3550 estimator) with the delay spread across links. `Environ.LEGACY_REWARD_WEIGHTS` reproduces the paper's Eq. 21.
2. **Guarded online fine-tuning for dynamic vehicle density** (`online_finetune.py`): loads the pre-trained DDQN and GraphSAGE and adapts them on traffic chunks of changing density. It uses a small learning rate, few updates, a sliding-window replay memory, and a rollback guard that rejects updates which lower V2I rate or raise V2V failure.
3. **Fair evaluation** (`compare_models.py`, `summarize_results.py`): tests models on identical seeded scenarios with the paper's protocol (200 samples per environment) and summarises them next to the paper's reported values.
4. **Fix:** the original code reused the first game's graph-neighbour lists in every later game; each topology now uses its own.

## Results (paired: 5 environments × 200 samples per density)

| Vehicles | V2I rate: paper / reproduced / fine-tuned | V2V success: paper / reproduced / fine-tuned | Avg V2V power: reproduced → fine-tuned |
|---|---|---|---|
| 20 | 177.5 / 161.4 / 168.6 | 97.8% / 95.5% / 91.9% | 172 → 115 mW (−33%) |
| 40 | 144.5 / 139.9 / 139.5 | 97.3% / 98.1% / 96.0% | 163 → 107 mW (−34%) |
| 60 | 123.9 / 123.7 / 121.2 | 96.9% / 98.2% / 96.6% | 167 → 117 mW (−30%) |

The fine-tuned model uses 30–34% less V2V transmit power with an unchanged V2I rate. The cost is 1.6–3.6 points of V2V success. Details and figures are in `results/`.

## Usage

Python 3.11 with TensorFlow 2.15, NumPy, NetworkX and Matplotlib.

```bash
# fine-tune the pre-trained model on changing densities (writes weight/finetune_v2/)
python online_finetune.py --rounds 6 --densities 20 40 60 --w-energy 0.05 --eval-samples 100 --fail-tol 0.01 --out-dir weight/finetune_v2

# paired evaluation with the paper protocol
python compare_models.py --model original --games 5 --samples 200
python compare_models.py --model finetuned_v2 --games 5 --samples 200
python summarize_results.py
```

`main.py` runs the original test (`agent.play()`); set `agent.dqn_weight_path` / `agent.G.weight_path` to test other weights.
