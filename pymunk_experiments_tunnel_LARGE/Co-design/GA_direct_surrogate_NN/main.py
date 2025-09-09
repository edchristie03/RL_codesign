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
from pymunk_experiments_tunnel_LARGE.RL.environment import Environment

algo.Environment = Environment
algo.shape_name = "Equi Triangle"
algo.vertex = [(-30, -30), (30, -30), (0, 30)]
algo.MIN_PREDICTED_FITNESS = -20000000

algo.EVAL_FREQ = 10000
algo.TOTAL_STEPS = 3000000

algo.BOUNDS = {
    'base_width': (30, 400),
    'finger1_length': (10, 300),
    'finger2_length': (10, 300),
    'finger3_length': (10, 300),
    'finger4_length': (10, 300),
    'finger1_width': (1, 30),
    'finger2_width': (1, 30),
    'finger3_width': (1, 30),
    'finger4_width': (1, 30),
    'finger1_rotation_size': (1, 200),  # Will be scaled by /1000
    'finger2_rotation_size': (1, 200),  # Will be scaled by /1000
    'finger3_rotation_size': (1, 200),  # Will be scaled by /1000
    'finger4_rotation_size': (1, 200),   # Will be scaled by /1000
    'x_action': (100, 1000),  # x position of the action point
    'y_action': (100, 1000)   # y position of the action point
}


if __name__ == "__main__":
    # Choose what to run:
    OPTION = 11  # 1: Run optimization with surrogate,
                # 2: Test best design,
                # 3: Analyze results,
                # 4: Analyze surrogate predictions
                # 5: Print experiment config,
                # 6: Run comparison study between surrogate and baseline
                # 7: Run optimization without surrogate
                # 8: Run optimization without surrogate over different shapes
                # 9: Average results over comparison different seeds
                # 10: Exploration analysis

    if OPTION == 1:
        experiment_id = algo.get_next_experiment_id()
        print(f"Starting simplified co-design experiment {experiment_id}")

        seed = 42  # Fixed seed for reproducibility
        algo.set_all_seeds(seed)

        codesign = algo.GACoDesign(experiment_id, seed=seed)
        best_design, best_fitness = codesign.run_optimization(base_seed=seed)

        print(f"\nOptimization complete!")
        print(f"Best design: {best_design}")
        print(f"Best fitness: {best_fitness:.2f}")

    elif OPTION == 2:
        experiment_id = algo.get_next_experiment_id() - 1
        if experiment_id < 0:
            print("No experiments found. Run optimization first.")
        else:
            experiment_id = f"Baseline/1/"
            print(f"Testing best design from experiment {experiment_id}")
            algo.test_best_design(experiment_id)

    elif OPTION == 3:
        experiment_id = algo.get_next_experiment_id() - 1
        if experiment_id < 0:
            print("No experiments found. Run optimization first.")
        else:
            experiment_id = f"Comparisons/1/surrogate_run1"
            print(f"Analyzing results from experiment {experiment_id}")
            algo.analyze_results(experiment_id)

    elif OPTION == 4:
        experiment_id = algo.get_next_experiment_id() - 1
        if experiment_id < 0:
            print("No experiments found. Run optimization first.")
        else:
            experiment_id = f"Comparisons/1/surrogate_run0"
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

        codesign = algo.BaselineCoDesign(experiment_id, seed=seed)

        algo.INITIAL_SAMPLES = algo.POPULATION_SIZE

        best_design, best_fitness, best_gen = codesign.run_optimization(base_seed=seed)

        print(f"\nOptimization complete!")
        print(f"Best design: {best_design}")
        print(f"Best fitness: {best_fitness:.2f}")

    elif OPTION == 8:
        # Run optimization without surrogate over different shapes

        shape_vertices = {
            #"Large Circle": [],
            "Square": [(-30, -30), (30, -30), (30, 30), (-30, 30)]}

        for shape_name, vertices in shape_vertices.items():

            algo.shape_name = shape_name
            algo.vertex = vertices

            experiment_id = algo.get_next_baseline_experiment_id()
            print(f"Starting optimization without surrogate (experiment ID: {experiment_id})")
            seed = 42

            algo.set_all_seeds(seed)
            experiment_id = f"Baseline/{experiment_id}/"

            codesign = algo.BaselineCoDesign(experiment_id, seed=seed)
            best_design, best_fitness = codesign.run_optimization(base_seed=seed)

            print(f"\nOptimization complete!")
            print(f"Best design: {best_design}")
            print(f"Best fitness: {best_fitness:.2f}")

    elif OPTION == 9:

        experiment_id = f"Comparisons/3/"
        # Check how many runs are in the experiment
        algo.average_comparison_seeds(experiment_id, n_runs=9)

    elif OPTION == 10:

        experiment_id = f"Comparisons/3/"

        # # Check how many runs are in the experiment
        analyzer = algo.ExplorationAnalysis()

        # Load and analyze
        surrogate_metrics, baseline_metrics, random_metrics, random_uniform_metrics = analyzer.load_and_analyze(
            experiment_id, n_runs=9)

        if not surrogate_metrics or not baseline_metrics:
            print("No data found - check your experiment paths")

        # Create comparison
        stats_data, raw_values = analyzer.create_simple_comparison(surrogate_metrics, baseline_metrics, random_metrics,
                                                                   random_uniform_metrics)

        # Plot results
        fig = analyzer.plot_simple_comparison(stats_data, raw_values, experiment_id)

        # Print summary
        analyzer.print_simple_summary(stats_data)

    elif OPTION == 11:

        experiment_id = f"Comparisons/3"
        algo.average_spearman_over_seeds(experiment_id, n_seeds=9)



