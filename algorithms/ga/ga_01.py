import random
from utils.fitness import calculate_fitness, calculate_weight, calculate_value
from utils.validation import is_feasible
from algorithms.operators import (OPTIONS, roulette_selection, two_point_crossover,swap_mutation, replace_worst)

def solve(items, capacity, population_size=50, generations=100, seed=42,mutation_rate=0.1, elite_size=1, local_search=None,ls_rate=1.0, history=None):
    rng = random.Random(seed)
    n = len(items)

    if n == 0:
        return [], 0, 0, True

    def improve(chromosome):
        if local_search is not None and rng.random() < ls_rate:
            return local_search(chromosome, items, capacity, rng)
        return chromosome

    # Initial population
    population = []
    for _ in range(population_size):
        chromosome = [rng.randint(0, 1) for _ in range(n)]
        chromosome = repair_solution(chromosome, items, capacity)
        population.append(improve(chromosome))

    # Evaluate fitness
    fits = [calculate_fitness(c, items, capacity) for c in population]
    best_idx = fits.index(max(fits))
    best_solution = population[best_idx].copy()
    best_fit = fits[best_idx]
    if history is not None:
        history.append(best_fit)

    for _ in range(generations):
        # Elitism
        ranked = sorted(range(population_size),key=lambda i: fits[i],reverse=True)
        new_population = [population[i].copy()for i in ranked[:elite_size]]
 
        while len(new_population) < population_size:
            if OPTIONS["selection"] == "roulette":
                parent_a = roulette_selection(population, fits, rng)
                parent_b = roulette_selection(population, fits, rng)
            else:
                parent_a = selection(population, fits, rng)
                parent_b = selection(population, fits, rng)

            if OPTIONS["crossover"] == "two_point":
                child = two_point_crossover(parent_a, parent_b, rng)
            else:
                child = crossover(parent_a, parent_b, rng)

            if OPTIONS["mutation"] == "swap":
                child = swap_mutation(child, rng, mutation_rate)
            else:
                child = mutation(child, rng, mutation_rate)

            child = repair_solution(child, items, capacity)
            child = improve(child)
            new_population.append(child)

        if OPTIONS["survivor"] == "replace_worst":
            population = replace_worst(population, new_population[elite_size:],
                                       lambda c: calculate_fitness(c, items, capacity))
        else:
            population = new_population
                   
        fits = [calculate_fitness(c, items, capacity) for c in population]

        gen_best = fits.index(max(fits))
        if fits[gen_best] > best_fit:
            best_fit = fits[gen_best]
            best_solution = population[gen_best].copy()
        if history is not None:
            history.append(best_fit)

    total_weight = calculate_weight(best_solution, items)
    total_value = calculate_value(best_solution, items)
    feasible = is_feasible(best_solution, items, capacity, "01")

    return best_solution, total_weight, total_value, feasible


def selection(population, fits, rng):
    a = rng.randrange(len(population))
    b = rng.randrange(len(population))
    return population[a] if fits[a] > fits[b] else population[b]

def crossover(parent1, parent2, rng):
    if len(parent1) < 2:
        return parent1.copy()
    point = rng.randint(1, len(parent1) - 1)
    child = parent1[:point] + parent2[point:]
    return child


def mutation(chromosome, rng, mutation_rate=0.1):
    if rng.random() < mutation_rate:
        i = rng.randrange(len(chromosome))
        chromosome[i] = 1 - chromosome[i]
    return chromosome


def repair_solution(chromosome, items, capacity):
    weight = calculate_weight(chromosome, items)
    while weight > capacity:

        selected_items = [i for i in range(len(chromosome))if chromosome[i] == 1]
        if not selected_items:
            break
        worst_item = min(selected_items,key=lambda i: items[i]["value"] / max(items[i]["weight"], 1e-9))
        chromosome[worst_item] = 0
        weight = calculate_weight(chromosome, items)

    return chromosome
