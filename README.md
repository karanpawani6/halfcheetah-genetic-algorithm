# Evolutionary Optimization of Keyframe-Based Locomotion in MuJoCo

> **Course:** Introduction to Artificial Intelligence — IBA Karachi, Spring 2026  
> **Instructor:** Dr. Syed Ali Raza  
> **Result:** 🏆 Best reward of **~1930** using Tournament + Tournament selection (ranked **1st in class**)

---

## Overview

This project implements a **Genetic Algorithm (GA)** to optimize keyframe-based locomotion for the **HalfCheetah-v5** robot in the MuJoCo physics engine (via Gymnasium).

Instead of using traditional Reinforcement Learning, the agent's motion is represented as a **cyclic sequence of keyframes** — each keyframe defines 6 joint torque values and a duration. The GA evolves these keyframes over generations to maximize the robot's forward speed.

---

## What is a Keyframe?

Each keyframe is a vector of **7 values**:
```
[torque_0, torque_1, torque_2, torque_3, torque_4, torque_5, duration]
```
- **6 torque values** — joint forces in range `[-1, 1]`
- **1 duration** — how many timesteps this keyframe is applied (range `[10, 50]`)

The robot cycles through `K = 5` keyframes repeatedly during an episode.

---

## Genetic Algorithm Design

| Parameter | Value |
|---|---|
| Population size | 20 |
| Keyframes per individual (K) | 5 |
| Chromosome length | 35 (5 × 7) |
| Mutation probability | 0.2 |
| Mutation type | Gaussian (torques) + Integer noise (duration) |
| Crossover type | Single-point or Uniform (random per pair) |
| Elitism | Best-ever individual always preserved |

### Selection Methods Compared

**Parent Selection:**
- Fitness Proportionate (Roulette Wheel)
- Binary Tournament
- Truncation (top 50%)

**Survivor Selection:**
- Fitness Proportionate (Roulette Wheel)
- Binary Tournament
- Truncation (top N kept)

All **9 combinations** of parent × survivor selection were tested and compared.

---

## Results

| Combination | Best Reward |
|---|---|
| **Tournament + Tournament** | **~1930** ✅ Best |
| Tournament + Truncation | ~1620 |
| Roulette + Tournament | ~1300 |
| Roulette + Roulette | — |
| Roulette + Truncation | — |
| Tournament + Roulette | — |
| Truncation + Truncation | — |
| Truncation + Roulette | — |
| Truncation + Tournament | — |

### Convergence Plot

![Convergence Plot](convergence_plot.png)

The plot shows how the best episode reward improved across 500 generations for the top 3 combinations. Tournament + Tournament converged fastest and achieved the highest final reward.

---

## Project Structure

```
halfcheetah-genetic-algorithm/
│
├── half_cheetah.py                        # Main GA implementation
├── kf-halfcheetah.py                      # Starter keyframe runner (provided)
├── installation-test.py                   # Environment installation test
│
├── best_Proportional_and_Proportional.txt # Best keyframes per combination
├── best_Proportional_and_Tournament.txt
├── best_Proportional_and_Truncation.txt
├── best_Tournament_and_Proportional.txt
├── best_Tournament_and_Tournament.txt
├── best_Tournament_and_Truncation.txt
├── best_Truncation_and_Proportional.txt
├── best_Truncation_and_Tournament.txt
├── best_Truncation_and_Truncation.txt
│
├── convergence_plot.png                   # Convergence plot across generations
├── Assignment2-S26.pdf                    # Assignment description
└── README.md
```

---

## How to Run

### 1. Install dependencies

```bash
pip install gymnasium[mujoco] numpy matplotlib
```

### 2. Test your installation

```bash
python installation-test.py
```

### 3. Run the GA

```bash
python half_cheetah.py
```

You will be prompted to:
- Choose which selection combinations to run (e.g. `1,3,7` or `all`)
- Enter the number of generations

### 4. Replay the best keyframes

To visualize the best found solution:

```bash
python kf-halfcheetah.py
```

> **Tip:** Remove `render_mode="human"` from `gym.make()` during training to speed up simulation. Add it back for visualization.

---

## Tech Stack

- **Python 3.10+**
- **Gymnasium** — MuJoCo HalfCheetah-v5 environment
- **NumPy** — chromosome operations, mutation, crossover
- **Matplotlib** — convergence plotting

---

## Key Observations

- **Tournament selection** (both parent and survivor) was the strongest combination — it maintains selection pressure without being overly greedy.
- **Roulette wheel** struggled because early random chromosomes had very low (negative) rewards, making probability distribution noisy.
- **Truncation** converged quickly early on but sometimes lost diversity, causing stagnation in later generations.
- **Elitism** (always preserving the best-ever individual) was critical — without it, good solutions were occasionally lost.
