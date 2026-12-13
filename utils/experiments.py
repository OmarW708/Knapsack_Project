import statistics
import time

from algorithms.ga import ga_01, ga_unbounded
from algorithms.ma import ma_01, ma_unbounded
from algorithms.operators import OPTIONS

DEFAULTS = dict(pop_size=50, generations=100, mutation_rate=0.1, elite_size=1, ls_rate=1.0, ls_iterations=20, selection="tournament", crossover="single", mutation="default", survivor="generational")

def run_algo(method, ptype, items, capacity, seed, params=None):
    p = {**DEFAULTS, **(params or {})}
    for name in OPTIONS:
        OPTIONS[name] = p[name]
    hist = []
    kw = dict(population_size=int(p["pop_size"]), generations=int(p["generations"]),seed=int(seed), mutation_rate=p["mutation_rate"],elite_size=int(p["elite_size"]), history=hist)
    if method == "GA":
        fn = ga_01.solve if ptype == "01" else ga_unbounded.solve
    else:
        fn = ma_01.solve if ptype == "01" else ma_unbounded.solve
        kw["ls_rate"] = p["ls_rate"]
        if ptype == "unbounded":
            kw["ls_iterations"] = int(p["ls_iterations"])
    t0 = time.perf_counter()
    sol, weight, value, feasible = fn(items, capacity, **kw)
    elapsed = time.perf_counter() - t0
    return {"solution": sol, "weight": weight, "value": value, "feasible": feasible,"time": elapsed, "history": hist}


def run_many(method, ptype, items, capacity, seeds, params=None):
    return [run_algo(method, ptype, items, capacity, s, params) for s in seeds]


def gens_to_reach(history, fraction=0.99):
    final = history[-1]
    for g, h in enumerate(history):
        if h >= fraction * final:
            return g
    return len(history) - 1


def mean_history(runs):
    length = len(runs[0]["history"])
    means, stds = [], []
    for g in range(length):
        vals = [r["history"][g] for r in runs]
        means.append(statistics.mean(vals))
        stds.append(statistics.pstdev(vals))
    return means, stds


def summarize(runs):
    vals = [r["value"] for r in runs]
    return {
        "Mean value": round(statistics.mean(vals), 2),
        "Std": round(statistics.pstdev(vals), 2),
        "Best": max(vals),
        "Worst": min(vals),
        "Mean time (s)": round(statistics.mean(r["time"] for r in runs), 4),
        "Gens to reach 99%": round(statistics.mean(gens_to_reach(r["history"]) for r in runs), 1),
    }


def equal_time_generations(ga_time, ma_time, generations, cap=5000):
    if ga_time <= 0:
        return generations
    return int(min(cap, max(generations, generations * ma_time / ga_time)))


SWEEPS = {
    "Population size": ("pop_size", [10, 25, 50, 100, 150], ("GA", "MA")),
    "Generations": ("generations", [25, 50, 100, 200, 300], ("GA", "MA")),
    "Mutation rate": ("mutation_rate", [0.01, 0.05, 0.1, 0.2, 0.3], ("GA", "MA")),
    "LS rate": ("ls_rate", [0.0, 0.25, 0.5, 0.75, 1.0], ("MA",)),
    "LS iterations (Unbounded only)": ("ls_iterations", [0, 10, 20, 50, 100], ("MA",)),
    "Parent selection": ("selection", ["tournament", "roulette"], ("GA", "MA")),
    "Crossover": ("crossover", ["single", "two_point"], ("GA", "MA")),
    "Mutation method": ("mutation", ["default", "swap"], ("GA", "MA")),
    "Survivor selection": ("survivor", ["generational", "replace_worst"], ("GA", "MA")),
}

def sweep(param_name, ptype, items, capacity, seeds, base_params):
    key, values, methods = SWEEPS[param_name]
    rows = []
    for v in values:
        for method in methods:
            runs = run_many(method, ptype, items, capacity, seeds, {**base_params, key: v})
            vals = [r["value"] for r in runs]
            rows.append({"Parameter": param_name, "Value": v, "Method": method,
                         "Mean value": round(statistics.mean(vals), 2),
                         "Std": round(statistics.pstdev(vals), 2),
                         "Mean time (s)": round(statistics.mean(r["time"] for r in runs), 4)})
    return rows