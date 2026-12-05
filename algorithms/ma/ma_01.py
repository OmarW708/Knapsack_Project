from utils.fitness import calculate_fitness
from algorithms.ga.ga_01 import solve as ga_solve
import time
from data.instances import instance_20, instance_50, instance_100
from algorithms.ga.ga_01 import solve as ga_only

def local_search(chromosome, items, capacity, rng=None):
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

def solve(items, capacity, population_size=50, generations=100, seed=42,mutation_rate=0.1, elite_size=1, ls_rate=1.0, history=None):
    return ga_solve(items, capacity, population_size, generations, seed,mutation_rate=mutation_rate, elite_size=elite_size,local_search=local_search, ls_rate=ls_rate, history=history)

if __name__ == "__main__":
    for name, inst in (("20", instance_20), ("50", instance_50), ("100", instance_100)):
        for label, fn in (("GA", ga_only), ("MA", solve)):
            t0 = time.perf_counter()
            _, w, v, ok = fn(inst["items"], inst["capacity"])
            print(f"n={name:>3} {label}: value={v} weight={w} feasible={ok} "
                  f"time={time.perf_counter() - t0:.3f}s")