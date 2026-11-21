
def calculate_weight(solution, items):
    total_weight = 0

    for i in range(len(solution)):
        total_weight += solution[i] * items[i]["weight"]

    return total_weight


def calculate_value(solution, items):
    total_value = 0

    for i in range(len(solution)):
        total_value += solution[i] * items[i]["value"]

    return total_value


def calculate_fitness(solution, items, capacity):
    total_weight = calculate_weight(solution, items)
    total_value = calculate_value(solution, items)

    if total_weight <= capacity:
        return total_value

    return 0
