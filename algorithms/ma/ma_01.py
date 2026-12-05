import random
from utils.fitness import calculate_fitness, calculate_weight, calculate_value
from utils.validation import is_feasible


def create_chromosome(num_items):
    chromosome = []
    for i in range(num_items):
        chromosome.append(random.choice([0, 1]))
    return chromosome


def select_parent(population, items, capacity):
    best_parent = None
    best_fitness = -1

    for i in range(3):
        candidate = random.choice(population)
        score = calculate_fitness(candidate, items, capacity)
        if score > best_fitness:
            best_fitness = score
            best_parent = candidate

    return best_parent


def crossover(parent1, parent2):
    point = random.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def mutate(chromosome, mutation_rate):
    for i in range(len(chromosome)):
        if random.random() < mutation_rate:
            if chromosome[i] == 0:
                chromosome[i] = 1
            else:
                chromosome[i] = 0
    return chromosome


def local_search(chromosome, items, capacity):
    improved = chromosome.copy()
    current_fitness = calculate_fitness(improved, items, capacity)

    for i in range(len(improved)):
        if improved[i] == 0:
            improved[i] = 1
            new_fitness = calculate_fitness(improved, items, capacity)

            if new_fitness > current_fitness:
                current_fitness = new_fitness
            else:
                improved[i] = 0

    return improved

    #
    #def local_search(chromosome, items, capacity):
    # improved = chromosome.copy()
    # current_weight = calculate_weight(improved, items)
    # current_value = calculate_value(improved, items)

    # for i in range(len(improved)):
    #     if improved[i] == 0:
    #         new_weight = current_weight + items[i]["weight"]
    #         if new_weight <= capacity:
    #             improved[i] = 1
    #             current_weight = new_weight
    #             # current_value += items[i]["value"]
    # return improved

def solve(items, capacity, population_size=50, generations=100, seed=42):
    random.seed(seed)
    mutation_rate = 0.05
    num_items = len(items)

     
    population = []
    for i in range(population_size):
        chrom = create_chromosome(num_items)
        chrom = local_search(chrom, items, capacity)
        population.append(chrom)

    
    best_solution = [0] * num_items
    best_fitness = 0

    
    for gen in range(generations):
        new_population = []

        while len(new_population) < population_size:
            parent1 = select_parent(population, items, capacity)
            parent2 = select_parent(population, items, capacity)

            child1, child2 = crossover(parent1, parent2)

            child1 = mutate(child1, mutation_rate)
            child2 = mutate(child2, mutation_rate)

            child1 = local_search(child1, items, capacity)
            child2 = local_search(child2, items, capacity)

            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population

        for chrom in population:
            score = calculate_fitness(chrom, items, capacity)
            if score > best_fitness:
                best_fitness = score
                best_solution = chrom.copy()

    
    total_weight = calculate_weight(best_solution, items)
    total_value = calculate_value(best_solution, items)
    feasible = is_feasible(best_solution, items, capacity, "01")

    return best_solution, total_weight, total_value, feasible