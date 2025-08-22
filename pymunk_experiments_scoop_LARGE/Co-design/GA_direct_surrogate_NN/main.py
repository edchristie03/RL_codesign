import sys
import os

def add_project_root_to_path(levels_up=6):
    project_root = os.path.abspath(__file__)
    for _ in range(levels_up + 1):
        project_root = os.path.dirname(project_root)
    sys.path.insert(0, project_root)
    return project_root

add_project_root_to_path(5)

import Algorithms.GA_direct_surrogate_NN.algo as algo
from pymunk_experiments_scoop_LARGE.RL.environment import Environment

algo.Environment = Environment
algo.shape_name = "Circle"
algo.vertex = []
algo.MIN_PREDICTED_FITNESS = 250000

algo.EVAL_FREQ = 10000
algo.TOTAL_STEPS = 3000000

algo.BOUNDS = {
    'finger1_length': (150, 400),
    'finger2_length': (30, 400),
    'finger3_length': (30, 400),
    'finger4_length': (30, 400),
    'finger1_width': (1, 30),
    'finger2_width': (1, 30),
    'finger3_width': (1, 30),
    'finger4_width': (1, 30),
    'finger1_friction': (1, 10),        # Will be scaled by /10
    'finger2_friction': (1, 10),        # Will be scaled by /10
    'finger3_friction': (1, 10),        # Will be scaled by /10
    'finger4_friction': (1, 10),        # Will be scaled by /10
    'finger2_rotation_size': (1, 200),  # Will be scaled by /1000
    'finger3_rotation_size': (1, 200),  # Will be scaled by /1000
    'finger4_rotation_size': (1, 200)   # Will be scaled by /1000
}

if __name__ == "__main__":
    # Choose what to run:
    OPTION = 3  # 1: Run optimization with surrogate,
                # 2: Test best design,
                # 3: Analyze results,
                # 4: Analyze surrogate predictions
                # 5: Print experiment config,
                # 6: Run comparison study between surrogate and baseline
                # 7: Run optimization without surrogate
                # 8: Run optimization without surrogate over different shapes

    if OPTION == 1:
        experiment_id = algo.get_next_experiment_id()
        print(f"Starting simplified co-design experiment {experiment_id}")

        seed = 42  # Fixed seed for reproducibility
        algo.set_all_seeds(seed)

        codesign = algo.GACoDesign(experiment_id)
        best_design, best_fitness = codesign.run_optimization(base_seed=seed)

        print(f"\nOptimization complete!")
        print(f"Best design: {best_design}")
        print(f"Best fitness: {best_fitness:.2f}")

    elif OPTION == 2:
        experiment_id = algo.get_next_experiment_id() - 1
        if experiment_id < 0:
            print("No experiments found. Run optimization first.")
        else:
            experiment_id = f"Baseline/2"
            print(f"Testing best design from experiment {experiment_id}")
            algo.test_best_design(experiment_id)

    elif OPTION == 3:
        experiment_id = algo.get_next_experiment_id() - 1
        if experiment_id < 0:
            print("No experiments found. Run optimization first.")
        else:
            experiment_id = f"Baseline/2"
            print(f"Analyzing results from experiment {experiment_id}")
            algo.analyze_results_trained(experiment_id)

    elif OPTION == 4:
        experiment_id = algo.get_next_experiment_id() - 1
        if experiment_id < 1:
            print("No experiments found. Run optimization first.")
        else:
            print(f"Analyzing surrogate predictions from experiment {experiment_id}")
            algo.analyze_surrogate_predictions(experiment_id)

    elif OPTION == 5:

        experiment_id = algo.get_next_experiment_id() - 1
        algo.print_experiment_config(experiment_id=experiment_id)

    elif OPTION == 6:
        # Run comparison study
        base_experiment_id = algo.get_next_comparison_experiment_id()
        print(f"🔬 Starting comparison study (base ID: {base_experiment_id})")
        N_COMPARISON_RUNS = 2
        surrogate_results, baseline_results = algo.run_controlled_comparison(base_experiment_id, n_runs=N_COMPARISON_RUNS)

    elif OPTION == 7:
        # Run optimization without surrogate
        experiment_id = algo.get_next_baseline_experiment_id()
        print(f"Starting optimization without surrogate (experiment ID: {experiment_id})")
        seed = 42

        algo.set_all_seeds(seed)
        experiment_id = f"Baseline/{experiment_id}/"

        codesign = algo.BaselineCoDesign(experiment_id)

        algo.INITIAL_SAMPLES = algo.POPULATION_SIZE

        best_design, best_fitness, best_generation = codesign.run_optimization(base_seed=seed)

        print(f"\nOptimization complete!")
        print(f"Best design: {best_design}")
        print(f"Best fitness: {best_fitness:.2f}")

    elif OPTION == 8:
        # Run optimization without surrogate over different shapes

        shape_vertices = {
            "Large Circle": [],
            "Square": [(-30, -30), (30, -30), (30, 30), (-30, 30)]}

        for shape_name, vertices in shape_vertices.items():

            algo.shape_name = shape_name
            algo.vertex = vertices

            experiment_id = algo.get_next_baseline_experiment_id()
            print(f"Starting optimization without surrogate (experiment ID: {experiment_id})")
            seed = 42

            algo.set_all_seeds(seed)
            experiment_id = f"Baseline/{experiment_id}/"

            codesign = algo.BaselineCoDesign(experiment_id)
            best_design, best_fitness = codesign.run_optimization(base_seed=seed)

            print(f"\nOptimization complete!")
            print(f"Best design: {best_design}")
            print(f"Best fitness: {best_fitness:.2f}")