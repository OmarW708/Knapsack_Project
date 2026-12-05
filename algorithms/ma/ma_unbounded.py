from algorithms.ga.ga_unbounded import solve as ga_solve
import time
from data.instances import instance_20, instance_50, instance_100
from algorithms.ga.ga_unbounded import solve as ga_only
from utils.fitness import calculate_weight, calculate_value

def _local_search(solution, items, capacity, iterations, rng):
    n = len(items)
    weight = calculate_weight(solution, items)
    value = calculate_value(solution, items)

    for _ in range(iterations):
        j = rng.randrange(n)
        wj, vj = items[j]["weight"], items[j]["value"]

        if rng.random() < 0.5:
            if weight + wj <= capacity:
                solution[j] += 1
                weight += wj
                value += vj
        else:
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


def solve(items, capacity, population_size=50, generations=100, seed=42,mutation_rate=0.1, elite_size=1, ls_rate=1.0, ls_iterations=20, history=None):
    def local_search(chromosome, items, capacity, rng):
        return _local_search(list(chromosome), items, capacity, ls_iterations, rng)

    return ga_solve(items, capacity, population_size, generations, seed,mutation_rate=mutation_rate, elite_size=elite_size,local_search=local_search, ls_rate=ls_rate, history=history)

if __name__ == "__main__":
    for name, inst in (("20", instance_20), ("50", instance_50), ("100", instance_100)):
        for label, fn in (("GA", ga_only), ("MA", solve)):
            t0 = time.perf_counter()
            _, w, v, ok = fn(inst["items"], inst["capacity"])
            print(f"n={name:>3} {label}: value={v} weight={w} feasible={ok} "
                  f"time={time.perf_counter() - t0:.3f}s")