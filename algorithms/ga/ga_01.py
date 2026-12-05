import random
from utils.fitness import calculate_fitness, calculate_weight, calculate_value
from utils.validation import is_feasible

def solve(items, capacity, population_size=50, generations=100, seed=42,mutation_rate=0.1, elite_size=1, local_search=None, ls_rate=1.0, history=None):
    rng = random.Random(seed)
    n = len(items)

    if n == 0:
        return [], 0, 0, True

    def repair(solution):
        weight = calculate_weight(solution, items)
        while weight > capacity:
            selected = [i for i in range(n) if solution[i] == 1]
            if not selected:
                break
            worst = min(selected,
                        key=lambda i: items[i]["value"] / max(items[i]["weight"], 1e-9))
            solution[worst] = 0
            weight = calculate_weight(solution, items)
        return solution

    def improve(chromosome):
        if local_search is not None and rng.random() < ls_rate:
            return local_search(chromosome, items, capacity, rng)
        return chromosome

    def select(pop, fits):
        a = rng.randrange(len(pop))
        b = rng.randrange(len(pop))
        return pop[a] if fits[a] > fits[b] else pop[b]

    # Initial population
    population = []
    for _ in range(population_size):
        chromosome = repair([rng.randint(0, 1) for _ in range(n)])
        population.append(improve(chromosome))

    fits = [calculate_fitness(c, items, capacity) for c in population]
    best_idx = fits.index(max(fits))
    best_solution, best_fit = list(population[best_idx]), fits[best_idx]
    if history is not None:
        history.append(best_fit)

    for _ in range(generations):
        # Elitism: carry the best individuals over unchanged
        ranked = sorted(range(population_size), key=lambda i: fits[i], reverse=True)
        new_population = [list(population[i]) for i in ranked[:elite_size]]

        while len(new_population) < population_size:
            parent_a = select(population, fits)
            parent_b = select(population, fits)
            if n >= 2:
                point = rng.randint(1, n - 1)
                child = parent_a[:point] + parent_b[point:]
            else:
                child = list(parent_a)
            if rng.random() < mutation_rate:
                i = rng.randrange(n)
                child[i] = 1 - child[i]
            child = repair(child)
            new_population.append(improve(child))

        population = new_population
        fits = [calculate_fitness(c, items, capacity) for c in population]

        gen_best = fits.index(max(fits))
        if fits[gen_best] > best_fit:
            best_fit = fits[gen_best]
            best_solution = list(population[gen_best])
        if history is not None:
            history.append(best_fit)

    total_weight = calculate_weight(best_solution, items)
    total_value = calculate_value(best_solution, items)
    feasible = is_feasible(best_solution, items, capacity, "01")

    return best_solution, total_weight, total_value, feasible