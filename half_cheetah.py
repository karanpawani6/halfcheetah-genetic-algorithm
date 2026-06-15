import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# ── Environment & EA constants ────────────────────────────────────────────────
env = gym.make("HalfCheetah-v5")

NUM_KEYFRAMES = 5       # K  – keyframes per individual
POP_SIZE      = 20      # population size
CHROM_LEN     = NUM_KEYFRAMES * 7   # flat chromosome length (6 torques + 1 duration) * K


# ══════════════════════════════════════════════════════════════════════════════
# POPULATION
# ══════════════════════════════════════════════════════════════════════════════

def make_random_chromosome():
    """
    Build one chromosome as a flat numpy array of length CHROM_LEN.
    Each block of 7 values = [t0, t1, t2, t3, t4, t5, duration].
    Torques are in [-1, 1]; duration is an integer in [10, 50].
    """
    genes = []
    for _ in range(NUM_KEYFRAMES):
        torques  = np.random.uniform(-1.0, 1.0, 6)
        duration = float(np.random.randint(10, 51))
        genes.append(np.append(torques, duration))
    return np.concatenate(genes)


def initialise_population():
    """
    Create the starting population.
    One individual is seeded with the provided starter keyframes;
    the rest are randomly generated.
    """
    starter = np.array([
        -0.10,  0.05, -0.08,  0.12, -0.06,  0.03, 25.0,
         0.20, -0.15,  0.30, -0.10,  0.25, -0.05, 40.0,
         0.80, -0.40,  0.60, -0.30,  0.50, -0.20, 15.0,
         0.50, -0.20,  0.40, -0.15,  0.30, -0.10, 20.0,
         0.10,  0.00, -0.10,  0.05, -0.05,  0.02, 30.0,
    ], dtype=float)

    population = [starter]
    for _ in range(POP_SIZE - 1):
        population.append(make_random_chromosome())
    return population


# ══════════════════════════════════════════════════════════════════════════════
# FITNESS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_population(population):
    """
    Run every chromosome for one full episode and return a list of rewards.
    The chromosome is reshaped to (K, 7) to extract keyframes.
    """
    all_fitness = []
    for idx, chromosome in enumerate(population):
        obs, _ = env.reset()
        keyframes     = chromosome.reshape(NUM_KEYFRAMES, 7)
        kf_idx        = 0
        steps_left    = max(1, int(round(keyframes[kf_idx, -1])))
        total_reward  = 0.0

        while True:
            action = keyframes[kf_idx, :-1]
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps_left   -= 1

            if steps_left == 0:
                kf_idx     = (kf_idx + 1) % NUM_KEYFRAMES
                steps_left = max(1, int(round(keyframes[kf_idx, -1])))

            if terminated or truncated:
                print(f"    Chromosome {idx:2d}  reward = {total_reward:.2f}")
                all_fitness.append(total_reward)
                break

    return all_fitness


# ══════════════════════════════════════════════════════════════════════════════
# PARENT SELECTION  (returns indices into the population list)
# ══════════════════════════════════════════════════════════════════════════════

def roulette_wheel_selection(fitness_scores):
    """
    Fitness-proportionate (roulette wheel) selection.
    Shifts scores to non-negative so every individual has a chance.
    Selects 6 parents without replacement.
    """
    scores  = np.array(fitness_scores, dtype=float)
    scores -= scores.min() - 1.0          # shift so minimum = 1
    probs   = scores / scores.sum()
    return list(np.random.choice(len(fitness_scores), size=6,
                                 replace=False, p=probs))


def tournament_parent_selection(fitness_scores):
    """
    Binary tournament selection.
    Two candidates are drawn at random; the fitter one is chosen.
    Repeated 6 times to produce 6 parent indices.
    """
    chosen = []
    for _ in range(6):
        a, b = np.random.choice(len(fitness_scores), size=2, replace=False)
        chosen.append(a if fitness_scores[a] >= fitness_scores[b] else b)
    return chosen


def truncation_parent_selection(fitness_scores, top_fraction=0.5):
    """
    Truncation selection: restrict mating pool to the top fraction.
    Returns the indices of the top-k individuals.
    """
    k = max(2, int(len(fitness_scores) * top_fraction))
    return list(np.argsort(fitness_scores)[::-1][:k])


# ══════════════════════════════════════════════════════════════════════════════
# CROSSOVER
# ══════════════════════════════════════════════════════════════════════════════

def single_point_crossover(p1, p2):
    """Cut both parents at a random point and swap the tails."""
    cut = np.random.randint(1, len(p1))
    c1  = np.concatenate([p1[:cut], p2[cut:]])
    c2  = np.concatenate([p2[:cut], p1[cut:]])
    return c1, c2


def uniform_crossover(p1, p2):
    """Each gene is independently inherited from either parent with p=0.5."""
    mask = np.random.rand(len(p1)) > 0.5
    c1   = np.where(mask, p1, p2)
    c2   = np.where(mask, p2, p1)
    return c1, c2


def breed_offspring(parent_indices, population):
    """
    Pair up the selected parents and apply either single-point or
    uniform crossover (chosen randomly) to produce POP_SIZE children.
    """
    children = []
    while len(children) < POP_SIZE:
        for i in range(0, len(parent_indices) - 1, 2):
            p1 = population[parent_indices[i]]
            p2 = population[parent_indices[i + 1]]
            if np.random.rand() > 0.5:
                c1, c2 = single_point_crossover(p1, p2)
            else:
                c1, c2 = uniform_crossover(p1, p2)
            children.extend([c1, c2])
            if len(children) >= POP_SIZE:
                break
    return children[:POP_SIZE]


def generate_offspring(selection_code, population, fitness_scores):
    """Dispatch to the correct parent-selection method then breed."""
    if selection_code == "1":
        parents = roulette_wheel_selection(fitness_scores)
    elif selection_code == "2":
        parents = tournament_parent_selection(fitness_scores)
    elif selection_code == "3":
        parents = truncation_parent_selection(fitness_scores)
    else:
        print("Invalid parent-selection code.")
        return []
    return breed_offspring(parents, population)


# ══════════════════════════════════════════════════════════════════════════════
# MUTATION
# ══════════════════════════════════════════════════════════════════════════════

def mutate_chromosome(chromosome, mutation_prob=0.2):
    """
    Gene-wise Gaussian mutation.
    - Torque genes: add N(0, 0.15) noise, clip to [-1, 1].
    - Duration genes (every 7th value): add integer noise in [-5, 5], clip to [10, 50].
    """
    mutated = chromosome.copy()
    for i in range(len(mutated)):
        if np.random.rand() < mutation_prob:
            if (i + 1) % 7 == 0:   # duration gene
                delta      = np.random.randint(-5, 6)
                mutated[i] = float(np.clip(mutated[i] + delta, 10, 50))
            else:                   # torque gene
                mutated[i] = np.clip(mutated[i] + np.random.normal(0, 0.15), -1.0, 1.0)
    return mutated


# ══════════════════════════════════════════════════════════════════════════════
# SURVIVOR SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def proportional_survivor_selection(combined_pop, combined_fitness):
    """
    Roulette-wheel survivor selection over the combined (parent + offspring) pool.
    Selects POP_SIZE survivors without replacement.
    """
    scores  = np.array(combined_fitness, dtype=float)
    scores -= scores.min() - 1.0
    probs   = scores / scores.sum()
    indices = np.random.choice(len(combined_pop), size=POP_SIZE,
                               replace=False, p=probs)
    survivors = [combined_pop[i] for i in indices]
    surv_fit  = [combined_fitness[i] for i in indices]
    return survivors, surv_fit


def tournament_survivor_selection(combined_pop, combined_fitness):
    """
    Binary tournament survivor selection.
    Repeatedly picks the better of two random candidates until POP_SIZE survivors
    are chosen.
    """
    survivors = []
    surv_fit  = []
    while len(survivors) < POP_SIZE:
        a, b   = np.random.choice(len(combined_pop), size=2, replace=False)
        winner = a if combined_fitness[a] >= combined_fitness[b] else b
        survivors.append(combined_pop[winner])
        surv_fit.append(combined_fitness[winner])
    return survivors, surv_fit


def truncation_survivor_selection(combined_pop, combined_fitness):
    """
    Elitist truncation: keep the top POP_SIZE individuals from the combined pool.
    """
    top_indices = np.argsort(combined_fitness)[::-1][:POP_SIZE]
    survivors   = [combined_pop[i] for i in top_indices]
    surv_fit    = [combined_fitness[i] for i in top_indices]
    return survivors, surv_fit


def apply_survivor_selection(survivor_code, combined_pop, combined_fitness):
    """Dispatch to the correct survivor-selection method."""
    if survivor_code == "1":
        return proportional_survivor_selection(combined_pop, combined_fitness)
    elif survivor_code == "2":
        return tournament_survivor_selection(combined_pop, combined_fitness)
    elif survivor_code == "3":
        return truncation_survivor_selection(combined_pop, combined_fitness)
    else:
        print("Invalid survivor-selection code.")
        return [], []


# ══════════════════════════════════════════════════════════════════════════════
# SAVE BEST KEYFRAMES
# ══════════════════════════════════════════════════════════════════════════════

def save_best_keyframes(chromosome, filename="best_keyframes.txt"):
    """
    Write the best chromosome to a text file in the required format:
      Line 1  : number of keyframes
      Lines 2+: comma-separated [t0, t1, t2, t3, t4, t5, duration]
    """
    keyframes = chromosome.reshape(NUM_KEYFRAMES, 7)
    with open(filename, "w") as fh:
        fh.write(f"{NUM_KEYFRAMES}\n")
        for kf in keyframes:
            fh.write(", ".join(f"{v:.4f}" for v in kf) + "\n")
    print(f"    Saved keyframes -> {filename}")


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE EA RUN
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment(parent_code, survivor_code, label, num_generations):
    """
    Run one complete EA experiment and return:
        best_chromosome  - the best individual found
        reward_history   - list of best-ever reward at each generation
        best_reward      - scalar best reward
    """
    print(f"\n{'='*58}")
    print(f"  Experiment : {label}")
    print(f"{'='*58}")

    population     = initialise_population()
    fitness_scores = evaluate_population(population)

    best_chromosome = None
    best_reward     = float('-inf')
    reward_history  = []

    for gen in range(num_generations):
        print(f"\n  -- Generation {gen + 1} / {num_generations} --")

        # 1. Produce offspring
        offspring = generate_offspring(parent_code, population, fitness_scores)

        # 2. Mutate every offspring
        offspring = [mutate_chromosome(ch) for ch in offspring]

        # 3. Evaluate offspring
        offspring_fitness = evaluate_population(offspring)

        # 4. Combine parents + offspring, then select survivors
        combined_pop     = population + offspring
        combined_fitness = fitness_scores + offspring_fitness

        population, fitness_scores = apply_survivor_selection(
            survivor_code, combined_pop, combined_fitness)

        # 5. Elitism: re-inject best-ever if it was dropped
        if best_chromosome is not None:
            worst_idx = fitness_scores.index(min(fitness_scores))
            population[worst_idx]     = best_chromosome
            fitness_scores[worst_idx] = best_reward

        # 6. Update best-ever tracker
        gen_best = max(fitness_scores)
        if gen_best > best_reward:
            best_reward     = gen_best
            best_idx        = fitness_scores.index(gen_best)
            best_chromosome = population[best_idx].copy()
            safe            = label.replace(" ", "_").replace("+", "and")
            save_best_keyframes(best_chromosome, f"best_{safe}.txt")

        reward_history.append(best_reward)
        print(f"  Gen {gen+1:3d}  this-gen best = {gen_best:.2f}  "
              f"all-time best = {best_reward:.2f}")

    return best_chromosome, reward_history, best_reward


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — interactive menu
# ══════════════════════════════════════════════════════════════════════════════

ALL_COMBINATIONS = [
    {"parent": "1", "survivor": "1", "label": "Roulette + Roulette"},
    {"parent": "2", "survivor": "2", "label": "Tournament + Tournament"},
    {"parent": "3", "survivor": "3", "label": "Truncation + Truncation"},
    {"parent": "1", "survivor": "2", "label": "Roulette + Tournament"},
    {"parent": "1", "survivor": "3", "label": "Roulette + Truncation"},
    {"parent": "2", "survivor": "1", "label": "Tournament + Roulette"},
    {"parent": "2", "survivor": "3", "label": "Tournament + Truncation"},
    {"parent": "3", "survivor": "1", "label": "Truncation + Roulette"},
    {"parent": "3", "survivor": "2", "label": "Truncation + Tournament"},
]

print("\n" + "="*58)
print("  Assignment #2 -- EA Keyframe Optimization")
print("  HalfCheetah-v5 | IBA Karachi | Spring 2026")
print("="*58)
print("\nAvailable selection combinations:")
for i, combo in enumerate(ALL_COMBINATIONS):
    print(f"  {i+1}. {combo['label']}")

print("\nEnter numbers to run (comma-separated), e.g.  1,3,7")
print("Type  all  to run every combination.")
user_input = input("Your choice: ").strip()

if user_input.lower() == "all":
    chosen_combos = ALL_COMBINATIONS
else:
    chosen_combos = [ALL_COMBINATIONS[int(x.strip()) - 1]
                     for x in user_input.split(",")]

num_generations = int(input("Generations per combination: ").strip())

print(f"\nWill run {len(chosen_combos)} combination(s), "
      f"{num_generations} generation(s) each:")
for c in chosen_combos:
    print(f"  -> {c['label']}")

# ── Run all chosen combinations ───────────────────────────────────────────────
all_results         = {}
best_overall_chrom  = None
best_overall_reward = float('-inf')
best_overall_label  = ""

for combo in chosen_combos:
    chrom, history, best_r = run_experiment(
        combo["parent"], combo["survivor"], combo["label"], num_generations)

    all_results[combo["label"]] = history

    if best_r > best_overall_reward:
        best_overall_reward = best_r
        best_overall_chrom  = chrom
        best_overall_label  = combo["label"]

env.close()

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  FINAL RESULTS")
print("="*58)
for label, history in all_results.items():
    print(f"  {label:40s}  Best: {max(history):.2f}")

print(f"\n  Overall best combination : {best_overall_label}")
print(f"  Overall best reward      : {best_overall_reward:.2f}")

save_best_keyframes(best_overall_chrom, "best_keyframes.txt")

# ── Convergence plot ──────────────────────────────────────────────────────────
plt.figure(figsize=(14, 7))
for label, history in all_results.items():
    plt.plot(range(1, len(history) + 1), history, marker="o",
             markersize=3, linewidth=1.8, label=label)

plt.xlabel("Generation", fontsize=12)
plt.ylabel("Best Reward (all-time)", fontsize=12)
plt.title("Convergence Plot -- EA Keyframe Optimization\nHalfCheetah-v5",
          fontsize=13, fontweight="bold")
plt.legend(loc="upper left", fontsize=9)
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("convergence_plot.png", dpi=150)
plt.show()
print("Convergence plot saved -> convergence_plot.png")
