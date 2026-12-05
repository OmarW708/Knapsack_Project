def solve(items, capacity, population_size=50, generations=100, seed=42):
    """
    Implement Memetic Algorithm for the Unbounded Knapsack Problem

    The function should return:
        - best_solution
        - total_weight
        - total_value
        - is_feasible
    """
import random
from math import ceil

    pass



from utils.fitness import calculate_weight, calculate_value, calculate_fitness
from utils.validation import is_feasible


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _max_copies(items, capacity):
    """Upper bound for each gene: how many copies of an item fit alone."""
    return [capacity // item["weight"] for item in items]


def _worst_first_order(items):
    """Item indices sorted by value/weight ratio, worst ratio first."""
    return sorted(range(len(items)),
                  key=lambda i: items[i]["value"] / items[i]["weight"])


def _repair(solution, items, capacity, max_copies, worst_first):
    """
    Make a chromosome feasible (in place):
      1. clamp every gene to its upper bound
      2. while overweight, remove copies of items with the worst ratio first
    """
    for i in range(len(solution)):
        if solution[i] > max_copies[i]:
            solution[i] = max_copies[i]

    weight = calculate_weight(solution, items)
    if weight <= capacity:
        return solution

    for i in worst_first:
        if weight <= capacity:
            break
        if solution[i] == 0:
            continue
        item_weight = items[i]["weight"]
        needed = ceil((weight - capacity) / item_weight)
        removed = min(solution[i], needed)
        solution[i] -= removed
        weight -= removed * item_weight

    return solution


def _random_solution(items, capacity, rng):
    """Random feasible chromosome: visit items in random order, add a random amount that still fits."""
    solution = [0] * len(items)
    remaining = capacity
    order = list(range(len(items)))
    rng.shuffle(order)
    for i in order:
        fits = remaining // items[i]["weight"]
        copies = rng.randint(0, fits)
        solution[i] = copies
        remaining -= copies * items[i]["weight"]
    return solution


def _tournament(population, fitnesses, rng, k):
    """Pick k random individuals and return the best one."""
    contenders = rng.sample(range(len(population)), k)
    winner = max(contenders, key=lambda idx: fitnesses[idx])
    return population[winner]


def _crossover(parent1, parent2, rng):
    """Uniform crossover: each gene comes from a random parent."""
    return [parent1[i] if rng.random() < 0.5 else parent2[i]
            for i in range(len(parent1))]


def _mutate(solution, mutation_rate, max_copies, rng):
    """Each gene changes by +1 or -1 with probability mutation_rate (kept in [0, max])."""
    for i in range(len(solution)):
        if rng.random() < mutation_rate:
            solution[i] += rng.choice((-1, 1))
            solution[i] = max(0, min(max_copies[i], solution[i]))
    return solution


def _local_search(solution, items, capacity, iterations, rng):
    """
    First-improvement hill climbing (Lamarckian: the improved solution replaces the original).
    Neighborhood moves, sampled randomly:
      - ADD:  add one copy of item j (if it still fits)
      - SWAP: remove one copy of item i and add one copy of item j (if it fits and is worth more)
    REMOVE alone is never tried because all values are positive, so it can only lower the value.
    """
    n = len(items)
    weight = calculate_weight(solution, items)
    value = calculate_value(solution, items)

    for _ in range(iterations):
        j = rng.randrange(n)
        wj, vj = items[j]["weight"], items[j]["value"]

        if rng.random() < 0.5:
            # ADD move
            if weight + wj <= capacity:
                solution[j] += 1
                weight += wj
                value += vj
        else:
            # SWAP move
            i = rng.randrange(n)
            if i == j or solution[i] == 0:
                continue
            wi, vi = items[i]["weight"], items[i]["value"]
            if weight - wi + wj <= capacity and value - vi + vj > value:
                solution[i] -= 1
                solution[j] += 1
                weight += wj - wi
                value += vj - vi

    return solution


# ---------------------------------------------------------------------------
# Main algorithm
# ---------------------------------------------------------------------------

def _run(items, capacity, population_size, generations, seed,
         mutation_rate, crossover_rate, tournament_size, elite_size,
         ls_iterations, ls_rate):
    """Runs GA + Local Search. Returns (best_solution, history)."""
    rng = random.Random(seed)
    n = len(items)

    if n == 0:
        return [], []

    for item in items:
        if item["weight"] <= 0:
            raise ValueError("All item weights must be positive.")

    max_copies = _max_copies(items, capacity)
    worst_first = _worst_first_order(items)

    population_size = max(2, population_size)
    elite_size = min(elite_size, population_size)
    tournament_size = max(1, min(tournament_size, population_size))

    def evaluate(population):
        return [calculate_fitness(ind, items, capacity) for ind in population]

    population = [_random_solution(items, capacity, rng)
                  for _ in range(population_size)]
    fitnesses = evaluate(population)

    best = list(max(zip(fitnesses, population), key=lambda p: p[0])[1])
    best_fit = max(fitnesses)
    history = [(best_fit, sum(fitnesses) / len(fitnesses))]

    for _ in range(generations):
        # Elitism: carry the best individuals over unchanged
        ranked = sorted(range(population_size), key=lambda i: fitnesses[i], reverse=True)
        new_population = [list(population[i]) for i in ranked[:elite_size]]

        # Selection + Crossover + Mutation + Repair
        while len(new_population) < population_size:
            p1 = _tournament(population, fitnesses, rng, tournament_size)
            p2 = _tournament(population, fitnesses, rng, tournament_size)

            if rng.random() < crossover_rate:
                child = _crossover(p1, p2, rng)
            else:
                child = list(p1)

            child = _mutate(child, mutation_rate, max_copies, rng)
            child = _repair(child, items, capacity, max_copies, worst_first)
            new_population.append(child)

        population = new_population
        fitnesses = evaluate(population)

        # Local Search on the top ls_rate fraction (this is what makes it Memetic)
        if ls_iterations > 0:
            count = max(1, int(ls_rate * population_size))
            top = sorted(range(population_size), key=lambda i: fitnesses[i], reverse=True)[:count]
            for i in top:
                population[i] = _local_search(population[i], items, capacity, ls_iterations, rng)
                fitnesses[i] = calculate_fitness(population[i], items, capacity)

        gen_best = max(range(population_size), key=lambda i: fitnesses[i])
        if fitnesses[gen_best] > best_fit:
            best_fit = fitnesses[gen_best]
            best = list(population[gen_best])

        history.append((best_fit, sum(fitnesses) / len(fitnesses)))

    return best, history


def solve(items, capacity, population_size=50, generations=100, seed=42,
          mutation_rate=0.05, crossover_rate=0.9, tournament_size=3,
          elite_size=2, ls_iterations=20, ls_rate=0.2):
    """
    Memetic Algorithm (GA + Local Search) for the Unbounded Knapsack Problem.

    Returns a tuple:
        (best_solution, total_weight, total_value, is_feasible)

    Set ls_iterations=0 to run a plain GA (useful as the comparison baseline).
    """
    best, _ = _run(items, capacity, population_size, generations, seed,
                   mutation_rate, crossover_rate, tournament_size, elite_size,
                   ls_iterations, ls_rate)

    best = [int(g) for g in best]  # plain Python ints (validation rejects numpy ints)
    total_weight = calculate_weight(best, items)
    total_value = calculate_value(best, items)
    feasible = is_feasible(best, items, capacity, "unbounded")

    return best, total_weight, total_value, feasible


def solve_with_history(items, capacity, population_size=50, generations=100, seed=42,
                       mutation_rate=0.05, crossover_rate=0.9, tournament_size=3,
                       elite_size=2, ls_iterations=20, ls_rate=0.2):
    """
    Same as solve(), but also returns the convergence history:
        [(best_fitness, average_fitness), ...] one entry per generation (plus the initial one).
    Returns: ((best_solution, total_weight, total_value, is_feasible), history)
    """
    best, history = _run(items, capacity, population_size, generations, seed,
                         mutation_rate, crossover_rate, tournament_size, elite_size,
                         ls_iterations, ls_rate)

    best = [int(g) for g in best]
    result = (best,
              calculate_weight(best, items),
              calculate_value(best, items),
              is_feasible(best, items, capacity, "unbounded"))
    return result, history


# ---------------------------------------------------------------------------
# Quick self-test: GA vs MA vs exact DP  (python ma_unbounded.py)
# ---------------------------------------------------------------------------

def _dp_unbounded(items, capacity):
    dp = [0] * (capacity + 1)
    for c in range(1, capacity + 1):
        for item in items:
            if item["weight"] <= c:
                dp[c] = max(dp[c], dp[c - item["weight"]] + item["value"])
    return dp[capacity]


if __name__ == "__main__":
    from data.instances import instance_20, instance_50, instance_100   
    for name, inst in (("20", instance_20), ("50", instance_50), ("100", instance_100)):
        opt = _dp_unbounded(inst["items"], inst["capacity"])
        for label, ls in (("GA", 0), ("MA", 20)):
            _, w, v, ok = solve(inst["items"], inst["capacity"], ls_iterations=ls)
            gap = (opt - v) / opt * 100
            print(f"n={name:>3} {label}: value={v} weight={w} feasible={ok} "
                  f"opt={opt} gap={gap:.2f}%")
    pass
