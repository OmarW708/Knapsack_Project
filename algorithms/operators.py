# Extra operators (from the lectures)

# the GUI changes these values
OPTIONS = {"selection": "tournament", "crossover": "single", "mutation": "default", "survivor": "generational"}


def roulette_selection(population, fits, rng):
    if sum(fits) == 0:
        return rng.choice(population).copy()
    return rng.choices(population, weights=fits)[0].copy()


def two_point_crossover(parent1, parent2, rng):
    if len(parent1) < 3:
        return parent1.copy()
    a, b = sorted(rng.sample(range(1, len(parent1)), 2))
    return parent1[:a] + parent2[a:b] + parent1[b:]


def swap_mutation(chromosome, rng, mutation_rate):
    if len(chromosome) > 1 and rng.random() < mutation_rate:
        i, j = rng.sample(range(len(chromosome)), 2)
        chromosome[i], chromosome[j] = chromosome[j], chromosome[i]
    return chromosome


def replace_worst(population, children, fitness):
    population = [c.copy() for c in population]
    fits = [fitness(c) for c in population]
    for child in children:
        worst = fits.index(min(fits))
        child_fit = fitness(child)
        if child_fit > fits[worst]:
            population[worst] = child
            fits[worst] = child_fit
    return population