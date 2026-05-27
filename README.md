# Dual-Queue Lyapunov Optimization for Skill-Aware Task Assignment in Crowdsourcing

This repository contains the simulation framework for the paper:

> **Dual-Queue Lyapunov Optimization for Skill-Aware Task Assignment in Crowdsourcing**  
> Andrew Putra Kusuma, Han Yu  
> *IEEE International Conference on Web Services (ICWS) 2026 — Work-in-Progress*

---

## Overview

Crowdsourcing platforms face a critical failure mode during demand bursts: greedy skill-matching algorithms route specialized tasks to available generalist workers, who absorb them without completing them — saturating queues and causing cascading deadline failures. We term this the **sponge effect**.

This simulator implements and benchmarks **Dual-Queue**, an online task assignment algorithm grounded in Lyapunov drift-plus-penalty optimization. Each worker maintains both a physical queue of assigned tasks and a **virtual queue** that accumulates historical mismatch costs. The virtual queue generates principled backpressure that defers poor matches before they waste finite worker capacity.

Three algorithms are compared across a 3×3 grid of task specialization and workforce composition scenarios:

| Mode | Description |
|------|-------------|
| `BLIND` | Blind SMVM — skill-agnostic load balancer |
| `SMART` | Smart SMVM — greedy skill-aware, no mismatch memory |
| `DUAL` | Dual-Queue — Lyapunov-grounded with virtual queue admission control |

---

## Requirements

- Python 3.9+
- Dependencies listed in `requirements.txt`

Install with:

```bash
pip install -r requirements.txt
```

---

## Usage

### Quick run (reduced slots for speed)

```bash
python simulation.py
```

This runs the full 3×3 scenario grid with `N_SEEDS=5` and `NUM_SLOTS=2000`, printing a results table to stdout.

### Replicating paper results

To replicate the results reported in the paper, set `NUM_SLOTS = 10000` and `N_SEEDS = 10` in `run_3x3_scenarios()`:

```python
N_SEEDS = 10
NUM_SLOTS = 10000
```

Seeds are drawn from `range(42, 42 + N_SEEDS)` for strict deterministic reproducibility.

### Running a single scenario

```python
from simulation import simulate_system

system, worker_states = simulate_system(
    num_workers=100,
    num_time_slots=10000,
    phi_value=25.0,
    worker_spec_ratio=0.2,   # Minority workforce
    task_spec_ratio=0.8,     # Majority task specialization
    ttl_range=(150, 300),
    lambda_mismatch=2.0,
    congestion_alpha=0.05,
    mode='DUAL',             # 'BLIND', 'SMART', or 'DUAL'
)

stats = system.get_statistics()
```

---

## Simulation Design

### Traffic model
Tasks arrive via a two-state **Markov-Modulated Poisson Process (MMPP)**:
- Calm phase: λ = 20 tasks/slot
- Storm phase: λ = 50 tasks/slot
- Transition probabilities: P(calm→storm) = 0.05, P(storm→calm) = 0.1

### Task generation
Each task has a 10-dimensional skill requirement vector. The primary required skill dimension is sampled from a **Zipfian distribution** (α ∈ {0.5, 1.0, 2.0} depending on `task_spec_ratio`), reflecting the long-tailed demand observed in real-world crowdsourcing platforms. Each task carries a TTL deadline drawn uniformly from `ttl_range`; tasks that expire contribute zero utility.

### Worker model
Workers are either **specialists** (skill profile concentrated around a random archetype) or **generalists** (uniformly distributed skills). The `worker_spec_ratio` controls the proportion of specialists. Worker reliability `r_w ∈ [0.6, 0.7)` is fixed to isolate queueing effects.

### Skill suitability
Suitability is computed via an asymmetric Gaussian metric that penalises skill deficits (missing a required skill) far more heavily than skill excess (being overqualified), with a 40:1 penalty ratio.

### Scoring function (Dual-Queue)

```
Score(w, i, t) = σ_w · r_w  −  Q_w(t)  −  C_{w,i} · (Φ + Q̄_w(t))
```

where `Q_w(t)` is the physical queue length, `Q̄_w(t)` is the virtual mismatch queue, `C_{w,i}` is the mismatch cost, and `Φ` is the penalty weight. If the best available score is negative, the task is deferred (pre-assignment rejection).

---

## Output

The simulation prints a tab-separated results table with the following columns per scenario and algorithm:

| Column | Description |
|--------|-------------|
| Quality | Mean completion quality (skill suitability of completed tasks) |
| AsgnWait | Mean time tasks waited in the global queue before assignment |
| Time | Mean end-to-end task completion time (slots) |
| Queue | Mean physical queue depth per worker |
| Throughput | Total successfully completed tasks |
| Unassigned | Tasks that expired in the global queue (pre-assignment) |
| Failed | Tasks that expired in worker queues (post-assignment) |

---

## Citation

If you use this simulator in your work, please cite:

```bibtex
@inproceedings{kusuma2026dualqueue,
  title     = {Dual-Queue {Lyapunov} Optimization for Skill-Aware Task Assignment in Crowdsourcing},
  author    = {Kusuma, Andrew Putra and Yu, Han},
  booktitle = {Proceedings of the IEEE International Conference on Web Services (ICWS)},
  year      = {2026},
  note      = {Work-in-Progress}
}
```

---

## License

This repository is released for academic reproducibility. Please contact the authors for other uses.
