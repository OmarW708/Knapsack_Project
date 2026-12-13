import random
from utils.fitness import calculate_weight, calculate_value, calculate_fitness
from utils.validation import is_feasible
from algorithms.operators import (OPTIONS, roulette_selection, two_point_crossover,swap_mutation, replace_worst)

def solve(items, capacity, population_size=50, generations=100, seed=42,mutation_rate=0.1, elite_size=1,local_search=None, ls_rate=1.0, history=None):
    rng = random.Random(seed) 

    if len(items) == 0:
        return [], 0, 0, True  

    def improve(chromosome):
        if local_search is not None and rng.random() < ls_rate:
            return local_search(chromosome, items, capacity, rng)
        return chromosome

    population = []
    for _ in range(population_size):
        chromosome = []
        for item in items:
            max_count = capacity // item["weight"]
            chromosome.append(rng.randint(0, max_count))
        chromosome = repair_solution(chromosome, items, capacity)
        population.append(improve(chromosome))

    fits = [calculate_fitness(c, items, capacity) for c in population]
    best_idx = fits.index(max(fits))
    best_solution, best_fitness = population[best_idx].copy(), fits[best_idx]
    if history is not None:
        history.append(best_fitness)

    for _ in range(generations):
        ranked = sorted(range(population_size), key=lambda i: fits[i], reverse=True)
        new_population = [population[i].copy() for i in ranked[:elite_size]]

        while len(new_population) < population_size:
            if OPTIONS["selection"] == "roulette":
                parent1 = roulette_selection(population, fits, rng)
                parent2 = roulette_selection(population, fits, rng)
            else:
                parent1 = selection(population, items, capacity, rng)
                parent2 = selection(population, items, capacity, rng)

            if OPTIONS["crossover"] == "two_point":
                child = two_point_crossover(parent1, parent2, rng)
            else:
                child = crossover(parent1, parent2, rng)

            if OPTIONS["mutation"] == "swap":
                child = swap_mutation(child, rng, mutation_rate)
            else:
                child = mutation(child, items, capacity, rng, mutation_rate)

            child = repair_solution(child, items, capacity)
            new_population.append(improve(child))

        if OPTIONS["survivor"] == "replace_worst":
            population = replace_worst(population, new_population[elite_size:], lambda c: calculate_fitness(c, items, capacity))
        else:
            population = new_population
        fits = [calculate_fitness(c, items, capacity) for c in population]

        gen_best = fits.index(max(fits))
        if fits[gen_best] > best_fitness:
            best_fitness = fits[gen_best]
            best_solution = population[gen_best].copy()
        if history is not None:
            history.append(best_fitness)

    total_weight = calculate_weight(best_solution, items)
    total_value = calculate_value(best_solution, items)
    feasible = is_feasible(best_solution, items, capacity, "unbounded")

    return best_solution, total_weight, total_value, feasible

def selection(population, items, capacity, rng):
    tournament_size = 3
    candidates = rng.sample(population, min(tournament_size, len(population)))
    best = max(candidates, key=lambda chromosome: calculate_fitness(chromosome, items, capacity))
    return best.copy()

def crossover(parent1, parent2, rng):
    if len(parent1) < 2:
        return parent1.copy()
    point = rng.randint(1, len(parent1) - 1)
    return parent1[:point] + parent2[point:]

def mutation(chromosome, items, capacity, rng, mutation_rate=0.1):
    for i in range(len(chromosome)):
        if rng.random() < mutation_rate:
            max_count = capacity // items[i]["weight"]
            chromosome[i] = rng.randint(0, max_count)
    return chromosome

def repair_solution(chromosome, items, capacity):
    weight = calculate_weight(chromosome, items)
    while weight > capacity:
        selected_items = [i for i in range(len(chromosome)) if chromosome[i] > 0]
        if not selected_items:
            break
        worst_item = min(selected_items, key=lambda i: items[i]["value"] / items[i]["weight"])
        w = items[worst_item]["weight"]
        needed = -(-(weight - capacity) // w)
        removed = min(chromosome[worst_item], needed)
        chromosome[worst_item] -= removed
        weight -= removed * w
    return chromosome