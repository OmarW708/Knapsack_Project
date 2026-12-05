
import random

from utils.fitness import (
    calculate_weight,
    calculate_value,
    calculate_fitness
)

from utils.validation import (
    validate_chromosome,
    is_feasible
)


def solve(items, capacity, population_size=50, generations=100, seed=42):

    rng = random.Random(seed)

    # 1. Initialize Population
    population = []

    for _ in range(population_size):
        chromosome = []

        for item in items:
            max_count = capacity // item["weight"]
            gene = rng.randint(0, max_count)
            chromosome.append(gene)

        chromosome = repair_solution(chromosome, items, capacity)
        population.append(chromosome)

    # 2. Find Initial Best Solution
    best_solution = population[0].copy()
    best_fitness = calculate_fitness(
        best_solution, items, capacity
    )

    # 3. Genetic Algorithm Loop
    for generation in range(generations):

        new_population = []

        # Elitism: Keep the best solution
        new_population.append(best_solution.copy())

        while len(new_population) < population_size:

            # Selection
            parent1 = selection(population, items, capacity, rng)
            parent2 = selection(population, items, capacity, rng)

            # Crossover
            child = crossover(parent1, parent2, rng)

            # Mutation
            child = mutation(child, items, capacity, rng)

            # Repair
            child = repair_solution(child, items, capacity)

            new_population.append(child)

        population = new_population

        # Update Best Solution
        for chromosome in population:

            fitness = calculate_fitness(
                chromosome, items, capacity
            )

            if fitness > best_fitness:
                best_fitness = fitness
                best_solution = chromosome.copy()

    # 4. Calculate Final Results
    total_weight = calculate_weight(best_solution, items)
    total_value = calculate_value(best_solution, items)

    feasible = is_feasible(
        best_solution, items, capacity, "unbounded"
    )

    return {
        "best_solution": best_solution,
        "total_weight": total_weight,
        "total_value": total_value,
        "is_feasible": feasible
    }


# Selection: Tournament Selection
def selection(population, items, capacity, rng):

    tournament_size = 3

    candidates = rng.sample(
        population,
        min(tournament_size, len(population))
    )

    best = max(
        candidates,
        key=lambda chromosome: calculate_fitness(
            chromosome, items, capacity
        )
    )

    return best.copy()


# Crossover: One-Point Crossover
def crossover(parent1, parent2, rng):

    if len(parent1) < 2:
        return parent1.copy()

    point = rng.randint(1, len(parent1) - 1)

    child = (
        parent1[:point] +
        parent2[point:]
    )

    return child


# Mutation
def mutation(chromosome, items, capacity, rng):

    mutation_rate = 0.1

    for i in range(len(chromosome)):

        if rng.random() < mutation_rate:

            max_count = capacity // items[i]["weight"]

            chromosome[i] = rng.randint(0, max_count)

    return chromosome


# Repair Infeasible Solutions
def repair_solution(chromosome, items, capacity):

    while calculate_weight(chromosome, items) > capacity:

        selected_items = [
            i for i in range(len(chromosome))
            if chromosome[i] > 0
        ]

        if not selected_items:
            break

        # Remove item with lowest value-to-weight ratio
        worst_item = min(
            selected_items,
            key=lambda i:
            items[i]["value"] / items[i]["weight"]
        )

        chromosome[worst_item] -= 1

    return chromosome

