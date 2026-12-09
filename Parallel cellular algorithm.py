
import numpy as np

def fitness(sequence, processing_time, weights):
    completion_time = 0
    total_cost = 0

    for job in sequence:
        completion_time += processing_time[job - 1]
        total_cost += weights[job - 1] * completion_time

    return total_cost

n = 20
G = 2
T = 100

processing_time = [3, 2, 5, 1, 4, 2, 6, 3]
weights = [4, 3, 5, 2, 4, 6, 3, 5]

cells = [
    np.random.permutation(8) + 1
    for _ in range(n)
]

best_solution = None
best_fitness = float('inf')

for cell in cells:
    cost = fitness(cell, processing_time, weights)

    if cost < best_fitness:
        best_fitness = cost
        best_solution = cell.copy()

for t in range(T):
    new_cells = []

    for i in range(n):
        left = cells[(i - 1) % n]
        right = cells[(i + 1) % n]

        neighbors = [left, right]

        best_neighbor = min(
            neighbors,
            key=lambda x: fitness(x, processing_time, weights)
        )

        new_cell = best_neighbor.copy()

        a, b = np.random.choice(8, 2, replace=False)
        new_cell[a], new_cell[b] = new_cell[b], new_cell[a]

        if fitness(new_cell, processing_time, weights) < fitness(
            cells[i], processing_time, weights
        ):
            cells[i] = new_cell

        new_cells.append(cells[i].copy())

    cells = new_cells

    for cell in cells:
        cost = fitness(cell, processing_time, weights)

        if cost < best_fitness:
            best_fitness = cost
            best_solution = cell.copy()

print("Optimal Job Sequence:", best_solution)
print("Minimum Completion Cost:", best_fitness)
