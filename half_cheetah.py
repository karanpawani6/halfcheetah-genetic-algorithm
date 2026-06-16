import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# ─── Environment ───────────────────────────────────────────────
env = gym.make("HalfCheetah-v5")

K = 5
POP_SIZE = 20

# ─── Initialization ────────────────────────────────────────────
def random_chromosomes(K):
    keyframes = []
    for _ in range(K):
        torques = np.random.uniform(-1, 1, 6)
        duration = np.random.randint(10, 51)
        keyframes.append(np.append(torques, duration))
    return np.concatenate(keyframes)

def POPULATION():
    pop = []
    starter = np.array([
        -0.10,  0.05, -0.08,  0.12, -0.06,  0.03, 25,
         0.20, -0.15,  0.30, -0.10,  0.25, -0.05, 40,
         0.80, -0.40,  0.60, -0.30,  0.50, -0.20, 15,
         0.50, -0.20,  0.40, -0.15,  0.30, -0.10, 20,
         0.10,  0.00, -0.10,  0.05, -0.05,  0.02, 30
    ], dtype=float)
    pop.append(starter)
    for _ in range(POP_SIZE - 1):
        pop.append(random_chromosomes(K))
    return pop

# ─── Fitness ───────────────────────────────────────────────────
def compute_fitness(population):
    fitness_scores = []
    for chromosome_index in range(len(population)):
        observation, info = env.reset()
        keyframes = population[chromosome_index].reshape(K, 7)
        keyframe_index = 0
        remaining_steps = max(1, int(round(keyframes[keyframe_index][-1])))
        episode_reward = 0

        while True:
            action = keyframes[keyframe_index][:-1]
            observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            remaining_steps -= 1

            if remaining_steps == 0:
                keyframe_index = (keyframe_index + 1) % K
                remaining_steps = max(1, int(round(keyframes[keyframe_index][-1])))

            if terminated or truncated:
                print(f"  Chromosome {chromosome_index} reward: {episode_reward:.2f}")
                fitness_scores.append(episode_reward)
                break

    return fitness_scores

# ─── Parent Selection ──────────────────────────────────────────
def fitness_proportional_selection(fitness_scores):
    min_score = min(fitness_scores)
    shifted = [f - min_score + 1 for f in fitness_scores]
    total = sum(shifted)
    probabilities = [s / total for s in shifted]
    selected_indices = np.random.choice(
        len(fitness_scores),
        size=6,
        replace=False,
        p=probabilities
    )
    return selected_indices

def Binary_selecion(fitness_scores):
    selected_indices = []
    for _ in range(6):
        idx1, idx2 = np.random.choice(len(fitness_scores), size=2, replace=False)
        if fitness_scores[idx1] > fitness_scores[idx2]:
            selected_indices.append(idx1)
        else:
            selected_indices.append(idx2)
    return selected_indices

def truncation_selection(fitness_scores, percentage=0.5):
    k = int(len(fitness_scores) * percentage)
    sorted_indices = np.argsort(fitness_scores)[::-1]
    selected_indices = sorted_indices[:k]
    return selected_indices

# ─── Crossover ─────────────────────────────────────────────────
def single_point_crossover(parent1, parent2):
    point = np.random.randint(1, len(parent1))
    child1 = np.concatenate([parent1[:point], parent2[point:]])
    child2 = np.concatenate([parent2[:point], parent1[point:]])
    return child1, child2

def uniform_crossover(parent1, parent2):
    mask = np.random.rand(len(parent1)) > 0.5
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    return child1, child2

def produce_offspring(selected_indices, population):
    offspring = []
    while len(offspring) < POP_SIZE:
        for i in range(0, len(selected_indices) - 1, 2):
            parent1 = population[selected_indices[i]]
            parent2 = population[selected_indices[i + 1]]
            if np.random.rand() > 0.5:
                child1, child2 = single_point_crossover(parent1, parent2)
            else:
                child1, child2 = uniform_crossover(parent1, parent2)
            offspring.append(child1)
            offspring.append(child2)
            if len(offspring) >= POP_SIZE:
                break
    return offspring[:POP_SIZE]

def crossOver(selectionType, population, fitness_scores):
    if selectionType == "1":
        selected_indices = fitness_proportional_selection(fitness_scores)
    elif selectionType == "2":
        selected_indices = Binary_selecion(fitness_scores)
    elif selectionType == "3":
        selected_indices = truncation_selection(fitness_scores)
    else:
        print("select the correct method")
        return []
    return produce_offspring(selected_indices, population)

# ─── Mutation ──────────────────────────────────────────────────
def mutate(chromosome):
    mutated = chromosome.copy()
    for i in range(len(mutated)):
        if np.random.rand() < 0.2:
            if (i + 1) % 7 == 0:
                mutated[i] = np.clip(mutated[i] + np.random.randint(-5, 6), 10, 50)
            else:
                mutated[i] = np.clip(mutated[i] + np.random.normal(0, 0.1), -1, 1)
    return mutated

# ─── Survivor Selection ────────────────────────────────────────
def tournament_survivor_selection(combined_population, combined_fitness):
    next_generation = []
    next_fitness = []
    while len(next_generation) < POP_SIZE:
        idx1, idx2 = np.random.choice(len(combined_population), size=2, replace=False)
        if combined_fitness[idx1] > combined_fitness[idx2]:
            winner = idx1
        else:
            winner = idx2
        next_generation.append(combined_population[winner])
        next_fitness.append(combined_fitness[winner])
    return next_generation, next_fitness

def proportional_survivor_selection(combined_population, combined_fitness):
    min_score = min(combined_fitness)
    shifted = [f - min_score + 1 for f in combined_fitness]
    total = sum(shifted)
    probabilities = [s / total for s in shifted]
    selected_indices = np.random.choice(
        len(combined_population),
        size=POP_SIZE,
        replace=False,
        p=probabilities
    )
    next_generation = []
    next_fitness = []
    for i in selected_indices:
        next_generation.append(combined_population[i])
        next_fitness.append(combined_fitness[i])
    return next_generation, next_fitness

def truncation_survivor_selection(combined_population, combined_fitness):
    sorted_indices = np.argsort(combined_fitness)[::-1]
    k = int(len(combined_population) * 0.5)
    top_chromosomes = []
    top_fitness = []
    for i in sorted_indices[:k]:
        top_chromosomes.append(combined_population[i])
        top_fitness.append(combined_fitness[i])
    next_generation = []
    next_fitness = []
    while len(next_generation) < POP_SIZE:
        for i in range(len(top_chromosomes)):
            next_generation.append(top_chromosomes[i])
            next_fitness.append(top_fitness[i])
            if len(next_generation) == POP_SIZE:
                break
    return next_generation, next_fitness

def survivor_selection(selectionType, combined_population, combined_fitness):
    if selectionType == "1":
        return proportional_survivor_selection(combined_population, combined_fitness)
    elif selectionType == "2":
        return tournament_survivor_selection(combined_population, combined_fitness)
    elif selectionType == "3":
        return truncation_survivor_selection(combined_population, combined_fitness)
    else:
        print("select correct method")
        return [], []

# ─── Save Best Keyframes ───────────────────────────────────────
def save_best_keyframes(best_chromosome, filename="best_keyframes.txt"):
    with open(filename, "w") as f:
        f.write(f"{K}\n")
        keyframes = best_chromosome.reshape(K, 7)
        for keyframe in keyframes:
            values = ", ".join([str(round(v, 4)) for v in keyframe])
            f.write(values + "\n")
    print(f"  Best keyframes saved to {filename}")

# ─── Single Combination Run ────────────────────────────────────
def run_combination(selectionType, survivorType, label, GENERATIONS):
    print(f"\n{'='*55}")
    print(f"Running: {label}")
    print(f"{'='*55}")

    parents = POPULATION()
    parents_fitness = compute_fitness(parents)

    best_rewards = []
    best_chromosome = None
    best_reward_ever = float('-inf')

    for generation in range(GENERATIONS):
        print(f"\n  --- Generation {generation + 1} ---")

        offspring = crossOver(selectionType, parents, parents_fitness)

        for i in range(len(offspring)):
            offspring[i] = mutate(offspring[i])

        offspring_fitness = compute_fitness(offspring)

        combined_population = parents + offspring
        combined_fitness = parents_fitness + offspring_fitness

        parents, parents_fitness = survivor_selection(
            survivorType, combined_population, combined_fitness)

        if best_chromosome is not None:
            worst_idx = parents_fitness.index(min(parents_fitness))
            parents[worst_idx] = best_chromosome
            parents_fitness[worst_idx] = best_reward_ever

        generation_best = max(parents_fitness)

        if generation_best > best_reward_ever:
            best_reward_ever = generation_best
            best_idx = parents_fitness.index(generation_best)
            best_chromosome = parents[best_idx]
            safe_label = label.replace(' ', '_').replace('+', 'and')
            save_best_keyframes(best_chromosome, f"best_{safe_label}.txt")

        best_rewards.append(best_reward_ever)
        print(f"  Gen {generation+1} best: {generation_best:.2f} | Best ever: {best_reward_ever:.2f}")

    return best_chromosome, best_rewards, best_reward_ever

# ─── User Input — Combinations and Generations ─────────────────
all_combinations = [
    {"selectionType": "1", "survivorType": "1", "label": "Proportional + Proportional"},
    {"selectionType": "2", "survivorType": "2", "label": "Tournament + Tournament"},
    {"selectionType": "3", "survivorType": "3", "label": "Truncation + Truncation"},
    {"selectionType": "1", "survivorType": "2", "label": "Proportional + Tournament"},
    {"selectionType": "1", "survivorType": "3", "label": "Proportional + Truncation"},
    {"selectionType": "2", "survivorType": "1", "label": "Tournament + Proportional"},
    {"selectionType": "2", "survivorType": "3", "label": "Tournament + Truncation"},
    {"selectionType": "3", "survivorType": "1", "label": "Truncation + Proportional"},
    {"selectionType": "3", "survivorType": "2", "label": "Truncation + Tournament"},
]

print("\nAvailable combinations:")
for i, combo in enumerate(all_combinations):
    print(f"  {i + 1}. {combo['label']}")

print("\nEnter combination numbers to run (comma separated)")
print("Example: 1,3,7  OR  all  to run all 9")
user_input = input("Your choice: ").strip()

if user_input.lower() == "all":
    combinations = all_combinations
else:
    selected_numbers = [int(x.strip()) - 1 for x in user_input.split(",")]
    combinations = [all_combinations[i] for i in selected_numbers]

GENERATIONS = int(input("How many generations per combination: ").strip())

print(f"\nRunning {len(combinations)} combination(s) for {GENERATIONS} generations each:")
for combo in combinations:
    print(f"  → {combo['label']}")

# ─── Run Selected Combinations ─────────────────────────────────
all_results = {}
best_overall_chromosome = None
best_overall_reward = float('-inf')
best_overall_label = ""

for combo in combinations:
    best_chromosome, best_rewards, best_reward_ever = run_combination(
        combo["selectionType"],
        combo["survivorType"],
        combo["label"],
        GENERATIONS
    )
    all_results[combo["label"]] = best_rewards

    if best_reward_ever > best_overall_reward:
        best_overall_reward = best_reward_ever
        best_overall_chromosome = best_chromosome
        best_overall_label = combo["label"]

env.close()

# ─── Final Results ─────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"FINAL RESULTS SUMMARY")
print(f"{'='*55}")
for label, rewards in all_results.items():
    print(f"{label:40s} | Best: {max(rewards):.2f}")
print(f"\nBest overall: {best_overall_label}")
print(f"Best reward:  {best_overall_reward:.2f}")

save_best_keyframes(best_overall_chromosome, "best_keyframes.txt")

# ─── Convergence Plot ──────────────────────────────────────────
plt.figure(figsize=(14, 7))
for label, rewards in all_results.items():
    plt.plot(range(1, len(rewards) + 1), rewards, label=label)
plt.xlabel("Generation")
plt.ylabel("Best Reward Ever")
plt.title("Convergence Plot — Selected Combinations")
plt.legend(loc='upper left', fontsize=8)
plt.grid(True)
plt.tight_layout()
plt.savefig("convergence_plot.png", dpi=150)
plt.show()