import random

from utils.fitness import calculate_fitness, calculate_weight, calculate_value
from utils.validation import is_feasible


def solve(items, capacity, population_size=50, generations=100, seed=42):
    rng = random.Random(seed)
    n = len(items)
    mutation_rate = 0.1

<<<<<<< HEAD
    The function should return:
        - best_solution  
        - total_weight
        - total_value
        - is_feasible
    """

    pass

=======
    def repair(solution):
        weight = calculate_weight(solution, items)
        while weight > capacity:
            selected = [i for i in range(n) if solution[i] == 1]
            worst = min(selected, key=lambda i: items[i]["value"] / items[i]["weight"])
            solution[worst] = 0
            weight = calculate_weight(solution, items)
        return solution

    population = []
    for _ in range(population_size):
        chromosome = [rng.randint(0, 1) for _ in range(n)]
        population.append(repair(chromosome))

    def select(pop, fits):
        a = rng.randrange(len(pop))
        b = rng.randrange(len(pop))
        return pop[a] if fits[a] > fits[b] else pop[b]

    for _ in range(generations):
        fits = [calculate_fitness(c, items, capacity) for c in population]
        new_population = []
        for _ in range(population_size):
            parent_a = select(population, fits)
            parent_b = select(population, fits)
            point = rng.randint(1, n - 1)
            child = parent_a[:point] + parent_b[point:]
            if rng.random() < mutation_rate:
                i = rng.randrange(n)
                child[i] = 1 - child[i]
            new_population.append(repair(child))
        population = new_population

    fits = [calculate_fitness(c, items, capacity) for c in population]
    best_solution = population[fits.index(max(fits))]
    total_weight = calculate_weight(best_solution, items)
    total_value = calculate_value(best_solution, items)
    feasible = is_feasible(best_solution, items, capacity, "01")

    return best_solution, total_weight, total_value, feasible
>>>>>>> origin/alii
