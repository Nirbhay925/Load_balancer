"""
generate_data.py
Generates csv1.csv (bootstrap + training data) and csv2.csv (test tasks).

Called by main.py with user-specified row counts.
Time-based seed ensures different data every run.
"""

import csv
import random
import time

NUM_SERVERS_BASE = 6


def assign_best_server(cpu, memory, requests, num_servers=NUM_SERVERS_BASE):
    """
    Weighted score → server tier.
    15% random neighbour noise so data is not perfectly separable.
    """
    score = cpu * 0.50 + memory * 0.30 + requests * 0.20

    if   score < 22: base = random.randint(1, 2)
    elif score < 40: base = random.randint(1, 3)
    elif score < 56: base = random.randint(2, 4)
    elif score < 72: base = random.randint(3, 5)
    else:            base = random.randint(4, 6)

    if random.random() < 0.15:
        base = max(1, min(num_servers, base + random.choice([-1, 1])))
    return base


def generate_row(num_servers=NUM_SERVERS_BASE):
    load_type = random.choices(
        ["low", "medium", "high"], weights=[0.35, 0.40, 0.25]
    )[0]

    if load_type == "low":
        cpu      = random.randint(10, 40)
        memory   = random.randint(10, 45)
        requests = random.randint(5,  35)
    elif load_type == "medium":
        cpu      = random.randint(40, 70)
        memory   = random.randint(35, 70)
        requests = random.randint(30, 65)
    else:
        cpu      = random.randint(70, 100)
        memory   = random.randint(65, 100)
        requests = random.randint(60, 100)

    cpu_mem_ratio    = round(cpu      / max(memory, 1), 3)
    requests_per_cpu = round(requests / max(cpu,    1), 3)
    best             = assign_best_server(cpu, memory, requests, num_servers)
    return [cpu, memory, requests, cpu_mem_ratio, requests_per_cpu, best]


def write_csv(filepath, num_rows):
    rows = [generate_row() for _ in range(num_rows)]
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cpu", "memory", "requests",
                          "cpu_mem_ratio", "requests_per_cpu", "best_server"])
        writer.writerows(rows)
    print(f"    ✔  {filepath:<12}  {num_rows} rows written.")


def generate_files(num_train: int, num_test: int):
    """
    Entry point called by main.py.
    num_train → csv1.csv  (first 100 rows used for WRR, rest for ML training)
    num_test  → csv2.csv  (all rows used for ML testing/simulation)
    """
    random.seed(int(time.time() * 1000) % (2 ** 32))
    write_csv("csv1.csv", num_train)
    write_csv("csv2.csv", num_test)


if __name__ == "__main__":
    generate_files(350, 70)
