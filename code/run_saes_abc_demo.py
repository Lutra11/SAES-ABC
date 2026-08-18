from __future__ import annotations

from collections import Counter

from saes_abc import SAESABCConfig, SAESArtificialBeeColony, rastrigin, sphere
from landing_time_window import build_urban_logistics_instance, format_schedule_rows


def run_sphere_demo() -> None:
    config = SAESABCConfig(
        food_number=28,
        max_cycles=220,
        limit=45,
        seed=11,
        diversity_high_threshold=0.2,
        diversity_low_threshold=0.07,
        stagnation_threshold=12,
    )
    bounds = [(-5.12, 5.12)] * 20
    optimizer = SAESArtificialBeeColony(objective=sphere, bounds=bounds, config=config)
    result = optimizer.optimize()

    print("=== SAES-ABC benchmark demo: Sphere ===")
    print("Best value:", round(result.best_value, 8))
    print("Evaluations:", result.evaluations)
    print("State counts:", dict(Counter(result.state_history)))
    print("Last metrics:", result.metrics_history[-1])
    print()


def run_rastrigin_demo() -> None:
    config = SAESABCConfig(
        food_number=32,
        max_cycles=260,
        limit=50,
        seed=17,
        diversity_high_threshold=0.24,
        diversity_low_threshold=0.08,
        stagnation_threshold=14,
    )
    bounds = [(-5.12, 5.12)] * 15
    optimizer = SAESArtificialBeeColony(objective=rastrigin, bounds=bounds, config=config)
    result = optimizer.optimize()

    print("=== SAES-ABC benchmark demo: Rastrigin ===")
    print("Best value:", round(result.best_value, 8))
    print("Evaluations:", result.evaluations)
    print("State counts:", dict(Counter(result.state_history)))
    print("Last metrics:", result.metrics_history[-1])
    print()


def run_dynamic_landing_demo() -> None:
    problem = build_urban_logistics_instance(
        task_count=18,
        pad_count=2,
        seed=23,
        dynamic_ratio=0.35,
        emergency_ratio=0.2,
    )
    config = SAESABCConfig(
        food_number=36,
        max_cycles=320,
        limit=55,
        seed=23,
        diversity_high_threshold=0.18,
        diversity_low_threshold=0.05,
        feasible_ratio_threshold=0.3,
        stagnation_threshold=16,
        best_guidance=0.6,
        restart_ratio=0.3,
    )
    optimizer = SAESArtificialBeeColony(
        objective=problem.evaluate,
        bounds=problem.bounds,
        config=config,
    )
    result = optimizer.optimize()
    summary = result.best_evaluation.context

    print("=== SAES-ABC dynamic landing demo ===")
    print("Best penalized objective:", round(result.best_value, 6))
    print("Raw objective:", round(summary["total_weighted_deviation"], 6))
    print("Penalty:", round(result.best_evaluation.penalty, 6))
    print("Feasible:", result.best_evaluation.feasible)
    print("Order:", ", ".join(summary["order"]))
    print("State counts:", dict(Counter(result.state_history)))
    print("Last metrics:", result.metrics_history[-1])
    print("Top 8 scheduled landings:")
    for row in format_schedule_rows(summary["schedule"][:8]):
        print(" ", row)


if __name__ == "__main__":
    run_sphere_demo()
    run_rastrigin_demo()
    run_dynamic_landing_demo()
