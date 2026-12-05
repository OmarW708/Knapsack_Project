
def validate_chromosome(solution, items, problem_type):
    if len(solution) != len(items):
        return False

    for gene in solution:
        if not isinstance(gene, int) or isinstance(gene, bool):
            return False

        if gene < 0:
            return False

    if problem_type == "01":
        for gene in solution:
            if gene not in [0, 1]:
                return False

    elif problem_type != "unbounded":
        return False

    return True


def is_feasible(solution, items, capacity, problem_type):
    from utils.fitness import calculate_weight

    if not validate_chromosome(solution, items, problem_type):
        return False

    total_weight = calculate_weight(solution, items)

    return total_weight <= capacity


