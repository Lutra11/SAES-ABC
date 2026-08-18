from abc_basic import ABCConfig, ArtificialBeeColony, rastrigin, sphere
from run_saes_abc_demo import run_dynamic_landing_demo


def run_sphere_demo() -> None:
    config = ABCConfig(food_number=25, max_cycles=300, limit=60, seed=7)
    bounds = [(-5.12, 5.12)] * 20

    abc = ArtificialBeeColony(objective=sphere, bounds=bounds, config=config)
    result = abc.optimize()

    print("Sphere function demo")
    print("Best value:", result.best_value)
    print("First 5 coordinates:", result.best_position[:5])
    print("Evaluations:", result.evaluations)
    print("Final history value:", result.convergence_history[-1])
    print()


def run_rastrigin_demo() -> None:
    config = ABCConfig(food_number=30, max_cycles=400, limit=80, seed=21)
    bounds = [(-5.12, 5.12)] * 15

    abc = ArtificialBeeColony(objective=rastrigin, bounds=bounds, config=config)
    result = abc.optimize()

    print("Rastrigin function demo")
    print("Best value:", result.best_value)
    print("First 5 coordinates:", result.best_position[:5])
    print("Evaluations:", result.evaluations)
    print("Final history value:", result.convergence_history[-1])


if __name__ == "__main__":
    run_sphere_demo()
    run_rastrigin_demo()
    print()
    run_dynamic_landing_demo()
