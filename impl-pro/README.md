# ICM + RND Sparse-Reward Explorer

Curiosity-driven deep reinforcement learning for sparse-reward environments:
comparing a **vanilla DQN** baseline against two exploration-bonus methods —
**Intrinsic Curiosity Module (ICM)** and **Random Network Distillation (RND)** —
on MountainCar-v0 with a *sparse* extrinsic reward (+1 only at the goal flag).

---

## Architecture

```
                    ┌───────────┐
                    │  Mountain │
                    │  Car -v0  │
                    │ (sparse)  │
                    └─────┬─────┘
                          │  s, a, r_ext, s'
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
     ┌────────────┐ ┌───────────┐ ┌───────────┐
     │  Vanilla   │ │  DQN+ICM  │ │  DQN+RND  │
     │    DQN     │ │           │ │           │
     │            │ │ encoder→φ │ │ target(frz)│
     │ ext reward │ │ fwd: φ̂ₜ₊₁ │ │ predictor  │
     │    only    │ │ inv: â    │ │   → f̂(s)   │
     └────────────┘ └───────────┘ └───────────┘
           │              │              │
           ▼              ▼              ▼
       r = r_ext    r = r_ext +     r = r_ext +
                       β·||φ̂-φ||²     β·||f̂-f||²
```

### Gradient flow rules

| Component | Updated by | Frozen |
|-----------|-----------|--------|
| DQN Q-network | Q-learning TD error | — |
| DQN target | — (hard-copy every N steps) | ✓ |
| ICM encoder | Inverse loss + Forward loss (φₜ only) | — |
| ICM forward | Forward loss | — |
| ICM inverse | Inverse loss | — |
| RND target | — | ✓ (`.requires_grad_(False)` at init) |
| RND predictor | MSE(target, predictor) | — |

Key: ICM forward loss detaches φₜ₊₁ so the encoder cannot trivially collapse
the target.  RND target is *never* trained — no `.backward()`, no `.step()`.

---

## Files

```
src/explorer/
├── __init__.py        # Package exports
├── env_wrapper.py     # SparseRewardWrapper (reward=1 at position≥0.5, else 0)
├── vanilla_dqn.py     # DQN agent, Q-network, replay buffer
├── icm.py             # ICM: encoder, forward model, inverse model
├── rnd.py             # RND: frozen target, trainable predictor
├── runner.py          # Three-way training driver + RunningNormalizer
├── plot.py            # Matplotlib (Agg) comparison plots
└── cli.py             # argparse CLI (--mode vanilla|icm|rnd|all)
tests/
└── test_explorer.py   # Seeded smoke tests
run_vanilla.bat        # Windows launcher: vanilla DQN
run_icm.bat            # Windows launcher: ICM + DQN
run_rnd.bat            # Windows launcher: RND + DQN
run_all.bat            # Windows launcher: all three + plot
requirements.txt       # torch (CPU), gymnasium, numpy, matplotlib
Dockerfile             # CPU-only PyTorch image
docker-compose.yml     # Dev compose (500 episodes)
docker-compose.prod.yml# Prod compose (2000 episodes, restart: unless-stopped)
```

---

## Quick Start

### Local (Windows `.bat`)

```batch
run_all.bat
```

### CLI

```bash
# All three variants + comparison plot
python -m src.explorer.cli --mode all --episodes 500 --output output

# Single variant
python -m src.explorer.cli --mode icm --episodes 500 --output output
```

### Docker

```bash
# Dev
docker compose up --build

# Production
docker compose -f docker-compose.yml -f docker-compose.prod.yml up --build -d
```

### Tests

```bash
pytest tests/test_explorer.py -v
```

---

## Vault Citations

### Concepts

| Concept | Source | Relevance |
|---------|--------|-----------|
| **Intrinsic motivation** | Schmidhuber (1991) — *A possibility for implementing curiosity and boredom in model-building neural controllers* | Foundational idea: agents seek novelty/prediction error. |
| **Curiosity-driven exploration** | Pathak et al. (2017) — *Curiosity-driven Exploration by Self-Supervised Prediction* (ICM) | Forward + inverse dynamics models produce intrinsic reward. Encoder learns action-relevant features. |
| **Random Network Distillation** | Burda et al. (2018) — *Exploration by Random Network Distillation* | Frozen random target + trainable predictor → exploration bonus from prediction error. |
| **Deep Q-Networks** | Mnih et al. (2015) — *Human-level control through deep reinforcement learning* | Experience replay + target network stabilize off-policy Q-learning. |
| **Sparse rewards** | Bellemare et al. (2016) — *Unifying count-based exploration and intrinsic motivation* | Sparse extrinsic signals make exploration bonuses critical. |

### Patterns

- **Encoder gradient flow**: The ICM encoder is updated by *both* the inverse loss
  (forcing φ to encode action-relevant features) and the forward loss (forcing φ
  to be temporally predictable).  The forward-loss target φₜ₊₁ is detached to
  prevent representation collapse.
- **Frozen target distillation**: RND follows the distillation pattern — a
  frozen teacher (target network) provides targets that a student (predictor)
  tries to match.  Novel states → high distillation error → high intrinsic reward.
- **Running normalization**: Raw intrinsic rewards are normalized with a running
  mean/std estimate and clipped to keep reward scales stable across training.
- **Teardown ordering**: Environments are `.close()`-ed before model references
  are dropped, and all Matplotlib figures are explicitly closed after saving.

### Anti-patterns

- **Training the RND target network**: Would collapse intrinsic reward to zero
  everywhere, removing the exploration signal.
- **Not detaching φₜ₊₁ in ICM forward loss**: Lets the encoder cheat by making
  all φ vectors identical, minimising forward error trivially.
- **Bootstrapping from terminal states**: Terminated episodes (goal reached)
  must give target = r (no bootstrap), while truncated episodes (time-limit)
  may bootstrap from the last state.

### Best practices

- Use `requires_grad_(False)` at RND target initialisation time and never call
  `.train()` / `.backward()` on it.
- Set `matplotlib.use("Agg")` before any `pyplot` import for headless runs.
- Seed NumPy, PyTorch, and the environment identically for reproducibility.
- Track *extrinsic* reward separately for evaluation — the agent trains on
  combined reward but we compare on the sparse task signal.
- Use Pathak-style ICM defaults: forward-loss weight `beta=0.2` and intrinsic
  reward coefficient `lambda=0.1`; use Burda-style RND defaults:
  `coefficient_int=1.0` and `gamma_int=0.99`.
