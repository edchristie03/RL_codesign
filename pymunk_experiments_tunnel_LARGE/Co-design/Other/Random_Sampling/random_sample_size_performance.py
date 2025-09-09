import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
import json
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import random
import torch

import argparse

# Add command line argument parsing for SEED
parser = argparse.ArgumentParser(description='Random Sampling Experiment with configurable seed')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
parser.add_argument('--sample-sizes', type=int, nargs='+', default=[50, 100],
                   help='List of sample sizes to test (default: 50 100)')
parser.add_argument('--ID', type=int, default=100)
args = parser.parse_args()

# Override the default SEED with command line argument
SEED = args.seed
SAMPLE_SIZES = args.sample_sizes
EXPERIMENT_ID = args.ID

def add_project_root_to_path(levels_up=6):
    project_root = os.path.abspath(__file__)
    for _ in range(levels_up + 1):
        project_root = os.path.dirname(project_root)
    sys.path.insert(0, project_root)
    return project_root

add_project_root_to_path(4)


BOUNDS = {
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

vertex = [(-30, -30), (30, -30), (0, 30)]

# SEED = 43

# Import the RL training components
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pymunk_experiments_tunnel_LARGE.RL.environment import Environment

def train_single_design(design_vector, experiment_id, design_id, sample_size, seed=42):
    """
    Standalone function to train and evaluate a single design.
    Extracted from GACoDesign.train_and_evaluate_design to avoid overhead.

    Args:
        design_vector: The design parameters to train
        experiment_id: Overall experiment identifier
        design_id: Index of this design within the sample size batch
        sample_size: Total number of samples in this batch (for unique naming)
        seed: Random seed for reproducibility
    """
    print(f"🔧 Training design {design_id}: {design_vector}")

    N_ENVS = 8
    policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

    def make_env(vertex, rank, design_vector, render=False):
        def _init():
            env_seed = seed + rank
            set_all_seeds(env_seed)

            env = Environment(vertex, training=True, render_mode="human" if render else None,
                              design_vector=design_vector)
            env = Monitor(env)
            return env

        return _init

    class SaveBestWithStats(EvalCallback):
        def __init__(self, *args, vecnormalize, experiment_id, design_id, sample_size, **kwargs):
            super().__init__(*args, **kwargs)
            self.vecnormalize = vecnormalize
            self.experiment_id = experiment_id
            self.design_id = design_id
            self.sample_size = sample_size

        def _on_step(self) -> bool:
            old_reward = self.best_mean_reward
            continue_training = super()._on_step()

            if self.best_mean_reward > old_reward:
                stats_dir = f"Experiments/{self.experiment_id}/normalise_stats"
                os.makedirs(stats_dir, exist_ok=True)
                self.vecnormalize.save(f"{stats_dir}/n{self.sample_size}_design_{self.design_id}.pkl")

            return continue_training

    try:
        # Training envs
        train_env = SubprocVecEnv([make_env(vertex, i, design_vector) for i in range(N_ENVS)], start_method="spawn")
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False)

        # Evaluation env
        eval_env_fast = DummyVecEnv([make_env(vertex, 0, design_vector, render=False)])
        eval_env_fast = VecNormalize(eval_env_fast, norm_obs=True, norm_reward=False, training=False)
        eval_env_fast.obs_rms = train_env.obs_rms

        models_dir = f"Experiments/{experiment_id}/models/n{sample_size}_design_{design_id}"
        os.makedirs(models_dir, exist_ok=True)

        # Stop training if no model improvement after 1 evaluations
        stop_callback = StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=19,
            min_evals=10,
            verbose=1)

        best_ckpt = SaveBestWithStats(
            eval_env_fast,
            vecnormalize=train_env,
            experiment_id=experiment_id,
            design_id=design_id,
            sample_size=sample_size,
            best_model_save_path=models_dir,
            n_eval_episodes=10,
            eval_freq=10000,
            deterministic=True,
            render=False,
            verbose=0,
            callback_after_eval=stop_callback,
        )

        model = PPO(
            "MlpPolicy",
            train_env,
            n_steps=256,
            batch_size=512,
            verbose=0,
            tensorboard_log=f"Experiments/{experiment_id}/ppo_gripper_tensorboard/",
            policy_kwargs=policy_kwargs,
            ent_coef=0.05,
            learning_rate=1e-3,
            seed=seed
        )

        model.learn(total_timesteps=3000000, callback=[best_ckpt])

        train_env.close()
        eval_env_fast.close()

        # Load best model and do final evaluation
        best_model = PPO.load(f"{models_dir}/best_model")

        # Final evaluation
        test_env = DummyVecEnv(
            [lambda: Environment(vertex, training=False, render_mode=None, design_vector=design_vector)])

        stats_path = f"Experiments/{experiment_id}/normalise_stats/n{sample_size}_design_{design_id}.pkl"
        if os.path.exists(stats_path):
            test_env = VecNormalize.load(stats_path, test_env)
        else:
            test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

        test_env.training = False

        # Run evaluation episodes
        returns = []
        success_count = 0
        N_EVAL = 10

        for ep in range(N_EVAL):
            obs = test_env.reset()
            done = False
            total_reward = 0.0

            while not done:
                action, _ = best_model.predict(obs, deterministic=True)
                obs, reward, done, info = test_env.step(action)
                total_reward += reward

                if info[0].get('success', False):
                    success_count += 1

            returns.append(total_reward)

        fitness = np.mean(returns)
        success_rate = success_count / N_EVAL

        test_env.close()

        print(f"  ✅ Fitness: {fitness:.2f}, Success rate: {success_rate:.2f}")

        return fitness

    except Exception as e:
        print(f"  ❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return float('-inf')

class RandomSamplingExperiment:
    """Experiment to test pure random sampling with different sample sizes"""

    def __init__(self, experiment_id):
        self.experiment_id = experiment_id
        self.results = {}
        self.save_experiment_config()

    def save_experiment_config(self):
        """Save experiment configuration"""
        config = {
            'experiment_metadata': {
                'experiment_id': self.experiment_id,
                'timestamp': datetime.now().isoformat(),
                'experiment_type': 'random_sampling_baseline',
                'shape_name': 'Scoop',
                'vertex': vertex
            },
            'sample_sizes': SAMPLE_SIZES,
            'design_bounds': BOUNDS,
            'seed': SEED
        }

        # Create experiment directory
        experiment_dir = f"Experiments/{self.experiment_id}"
        os.makedirs(experiment_dir, exist_ok=True)

        # Save configuration
        config_path = f"{experiment_dir}/experiment_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"📋 Random sampling experiment configuration saved to {config_path}")

    def generate_clustered_samples(self, n_samples):
        """Generate diverse samples using clustering approach from main script"""
        print(f"Generating {n_samples} diverse samples using clustering...")

        # Generate 100,000 random designs for clustering
        all_samples = []
        for i in range(100000):
            design = []
            for param, (min_val, max_val) in BOUNDS.items():
                value = round(random.uniform(min_val, max_val), 2)
                design.append(int(value))
            all_samples.append(tuple(design))

        samples_array = np.array(all_samples)

        # Standardize features for clustering
        scaler = StandardScaler()
        samples_scaled = scaler.fit_transform(samples_array)

        # Cluster into n_samples clusters
        print(f"  Clustering 100,000 samples into {n_samples} clusters...")
        kmeans = KMeans(n_clusters=n_samples, random_state=SEED, n_init=10)
        cluster_labels = kmeans.fit_predict(samples_scaled)

        # Get cluster centers in original space
        cluster_centers_scaled = kmeans.cluster_centers_
        cluster_centers = scaler.inverse_transform(cluster_centers_scaled)

        # Round to integers and convert back to tuples
        diverse_designs = []
        for center in cluster_centers:
            design = []
            for i, (param, (min_val, max_val)) in enumerate(BOUNDS.items()):
                value = int(round(np.clip(center[i], min_val, max_val)))
                design.append(value)
            diverse_designs.append(tuple(design))

        print(f"  Generated {len(diverse_designs)} diverse designs")
        return diverse_designs

    def train_design(self, design, design_idx, total_designs, sample_size):
        """Train a single design and return its fitness"""
        print(f"Training design {design_idx + 1}/{total_designs}: {design}")

        fitness = train_single_design(
            design_vector=design,
            experiment_id=self.experiment_id,
            design_id=design_idx,
            sample_size=sample_size,
            seed=SEED
        )

        return fitness

    def run_sample_size_experiment(self, sample_sizes):
        """Run the experiment for different sample sizes"""
        print("🧪 RANDOM SAMPLING BASELINE EXPERIMENT")
        print("=" * 60)

        for n_samples in sample_sizes:
            print(f"\n{'=' * 40}")
            print(f"TESTING {n_samples} SAMPLES")
            print('=' * 40)

            # Generate diverse samples
            if "Clustered" in self.experiment_id:
                designs = self.generate_clustered_samples(n_samples)
            elif "Uniform" in self.experiment_id:
                # Generate 100,000 random designs for clustering
                designs = []
                for i in range(n_samples):
                    design = []
                    for param, (min_val, max_val) in BOUNDS.items():
                        value = round(random.uniform(min_val, max_val), 2)
                        design.append(int(value))
                    designs.append(tuple(design))
            else:
                raise ValueError("Experiment ID must contain either 'Clustered' or 'Uniform' to determine sampling method.")

            # Train all designs
            fitnesses = []
            for i, design in enumerate(designs):
                fitness = self.train_design(design, i, len(designs), n_samples)
                fitnesses.append(fitness)

            # Calculate statistics
            valid_fitnesses = [f for f in fitnesses if f != float('-inf')]

            if valid_fitnesses:
                mean_fitness = np.mean(valid_fitnesses)
                std_fitness = np.std(valid_fitnesses)
                best_fitness = np.max(valid_fitnesses)
                worst_fitness = np.min(valid_fitnesses)
                success_rate = len(valid_fitnesses) / len(fitnesses)
            else:
                mean_fitness = std_fitness = best_fitness = worst_fitness = 0
                success_rate = 0

            # Store results
            self.results[n_samples] = {
                'designs': designs,
                'fitnesses': fitnesses,
                'valid_fitnesses': valid_fitnesses,
                'mean_fitness': mean_fitness,
                'std_fitness': std_fitness,
                'best_fitness': best_fitness,
                'worst_fitness': worst_fitness,
                'success_rate': success_rate,
                'total_designs': len(designs),
                'valid_designs': len(valid_fitnesses)
            }

            # Print results for this sample size
            print(f"\n📊 Results for {n_samples} samples:")
            print(f"  Mean fitness: {mean_fitness:.2f} ± {std_fitness:.2f}")
            print(f"  Best fitness: {best_fitness:.2f}")
            print(f"  Worst fitness: {worst_fitness:.2f}")
            print(f"  Success rate: {success_rate:.2f} ({len(valid_fitnesses)}/{len(fitnesses)})")

            # Save intermediate results
            self.save_results()

        print(f"\n{'=' * 60}")
        print("EXPERIMENT COMPLETE")
        print('=' * 60)

        # Create summary plot
        self.create_summary_plot()
        self.print_summary()

    def save_results(self):
        """Save experiment results"""
        experiment_dir = f"Experiments/{self.experiment_id}"
        os.makedirs(experiment_dir, exist_ok=True)

        # Save detailed results as pickle
        results_path = f"{experiment_dir}/results.pkl"
        with open(results_path, 'wb') as f:
            pickle.dump(self.results, f)

        # Save summary as JSON (without full design details)
        summary_results = {}
        for n_samples, data in self.results.items():
            summary_results[str(n_samples)] = {
                'mean_fitness': float(data['mean_fitness']),
                'std_fitness': float(data['std_fitness']),
                'best_fitness': float(data['best_fitness']),
                'worst_fitness': float(data['worst_fitness']),
                'success_rate': float(data['success_rate']),
                'total_designs': data['total_designs'],
                'valid_designs': data['valid_designs']
            }

        summary_path = f"{experiment_dir}/summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary_results, f, indent=2)

    def create_summary_plot(self):
        """Create summary plots of the results"""
        if not self.results:
            print("No results to plot!")
            return

        # Convert to int
        sample_sizes = [int(i) for i in self.results.keys()]

        # Sort
        sample_sizes = sorted(sample_sizes)

        # Convert back to strings
        sample_sizes = [str(n) for n in sample_sizes]

        mean_fitnesses = [self.results[n]['mean_fitness'] for n in sample_sizes]
        std_fitnesses = [self.results[n]['std_fitness'] for n in sample_sizes]
        best_fitnesses = [self.results[n]['best_fitness'] for n in sample_sizes]

        # Create single plot
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))

        # Plot mean fitness with error bars
        ax.errorbar(sample_sizes, mean_fitnesses, yerr=std_fitnesses,
                    marker='o', capsize=5, linewidth=2, markersize=8,
                    label='Mean ± Std', color='blue', alpha=0.7)

        # Plot best fitness
        ax.plot(sample_sizes, best_fitnesses, marker='s', linewidth=2, markersize=8, color='red', label='Best Fitness',
                alpha=0.8)

        ax.set_xlabel('Number of Samples', fontsize=20)
        ax.set_ylabel('Fitness', fontsize=20)
        ax.set_title(f'Performance at Different Random Sample Sizes', fontsize=20, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=20)  # Both x and y axes
        ax.set_ylim(10000, 30000)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=20, loc='lower left')

        plt.tight_layout()

        # Save plot
        plot_path = f"Experiments/{self.experiment_id}/sampling_results.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 Results plot saved to: {plot_path}")
        plt.show()

    def print_summary(self):
        """Print a summary of all results"""
        print("\n📊 EXPERIMENT SUMMARY")
        print("=" * 60)
        print("Samples | Mean±Std    | Best     | Success Rate")
        print("-" * 60)

        for n_samples in sorted(self.results.keys()):
            data = self.results[n_samples]
            print(f"{n_samples:7d} | {data['mean_fitness']:6.1f}±{data['std_fitness']:4.1f} | "
                  f"{data['best_fitness']:7.1f} | {data['success_rate']:4.1%} ({data['valid_designs']}/{data['total_designs']})")

        # Find the point of diminishing returns
        sample_sizes = sorted(self.results.keys())
        best_fitnesses = [self.results[n]['best_fitness'] for n in sample_sizes]

        print(f"\n🎯 KEY INSIGHTS:")
        print(
            f"   Best overall fitness: {max(best_fitnesses):.1f} (with {sample_sizes[np.argmax(best_fitnesses)]} samples)")

        # Check for plateauing
        if len(best_fitnesses) >= 3:
            last_three_improvements = [best_fitnesses[i] - best_fitnesses[i - 1]
                                       for i in range(len(best_fitnesses) - 2, len(best_fitnesses))]
            avg_recent_improvement = np.mean(last_three_improvements)

            if avg_recent_improvement < 10:  # Arbitrary threshold
                print(f"   📉 Plateauing detected: Average improvement in last 2 steps = {avg_recent_improvement:.1f}")
            else:
                print(f"   📈 Still improving: Average improvement in last 2 steps = {avg_recent_improvement:.1f}")

def average_over_seeds(type='Uniform'):

    final_results = {'10': {'mean_fitness': [], 'best_fitness': []}, '30': {'mean_fitness': [], 'best_fitness': []},
                     '50': {'mean_fitness': [], 'best_fitness': []}, '70': {'mean_fitness': [], 'best_fitness': []},
                     '100': {'mean_fitness': [], 'best_fitness': []}}

    for f in os.listdir(f"Experiments/{type}"):

        results_path = f"Experiments/{type}/{f}/summary.json"

        try:

            with open(results_path, 'rb') as file:
                results = json.load(file)

            for n_samples in results.keys():
                final_results[n_samples]['mean_fitness'].append(results[n_samples]['mean_fitness'])
                final_results[n_samples]['best_fitness'].append(results[n_samples]['best_fitness'])

        except Exception as e:
            print(f"Failed to load results from {results_path}: {e}")
            continue

    # Extract sample sizes and convert to integers for proper ordering
    sample_sizes = sorted([int(k) for k in final_results.keys()])
    sample_labels = [str(s) for s in sample_sizes]

    # Calculate means and stds
    mean_fitness_means = []
    mean_fitness_stds = []
    best_fitness_means = []
    best_fitness_stds = []

    for size in sample_labels:
        # Mean fitness statistics
        mean_vals = final_results[size]['mean_fitness']
        mean_fitness_means.append(np.mean(mean_vals))
        mean_fitness_stds.append(np.std(mean_vals))

        # Best fitness statistics
        best_vals = final_results[size]['best_fitness']
        best_fitness_means.append(np.mean(best_vals))
        best_fitness_stds.append(np.std(best_vals))

    sample_sizes = [str(n) for n in sample_sizes]

    # Create single plot optimized for LaTeX side-by-side placement
    fig, ax = plt.subplots(1, 1, figsize=(6, 4.5))  # Smaller, better aspect ratio

    # Plot mean fitness with error bars
    ax.errorbar(sample_sizes, mean_fitness_means, yerr=mean_fitness_stds,
                marker='o', capsize=4, linewidth=2, markersize=6,
                label='Mean ± Std', color='blue', alpha=0.7)

    # Plot best fitness
    ax.errorbar(sample_sizes, best_fitness_means, yerr=best_fitness_stds,
                marker='s', linewidth=2, markersize=6, color='red',
                label='Best Fitness', alpha=0.8)

    ax.set_xlabel('Number of Samples', fontsize=14)
    ax.set_ylabel('Fitness', fontsize=14)
    ax.set_title('Performance at Different Random Sample Sizes\nAveraged over 10 seeds',
                 fontsize=12, fontweight='bold')  # Smaller title, split into 2 lines
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.set_ylim(10000, 30000)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc='lower left')

    plt.tight_layout()

    # Save plot with high DPI for crisp text
    plot_path = f"Experiments/{type}/seed_averaged_sampling_results.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📈 Results plot saved to: {plot_path}")
    plt.show()

def get_next_random_experiment_id():
    """Get the next random sampling experiment ID"""
    base_dir = "Experiments"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        return 1

    existing_ids = [int(f) for f in os.listdir(base_dir) if f.isdigit()]
    return max(existing_ids, default=0) + 1

def set_all_seeds(seed):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":
    # Set seed for reproducibility

    set_all_seeds(SEED)

    OPTION = 3

    if OPTION == 1:
        # Create and run experiment
        # experiment_id = get_next_random_experiment_id()
        experiment_id = f"Uniform/{EXPERIMENT_ID}"  # Override with command line ID

        print(f"Starting random sampling experiment {experiment_id}")

        experiment = RandomSamplingExperiment(experiment_id)

        experiment.run_sample_size_experiment(SAMPLE_SIZES)

        print(f"\n✅ Random sampling experiment {experiment_id} complete!")
        print(f"Results saved in: Experiments/{experiment_id}/")

    elif OPTION == 2:
        # Load existing results and plot
        experiment_id = 1
        results_path = f"Experiments/{experiment_id}/summary.json"

        experiment = RandomSamplingExperiment(experiment_id)

        with open(results_path, 'rb') as f:
            results = json.load(f)

        experiment.results = results

        experiment.create_summary_plot()

    elif OPTION == 3:
        average_over_seeds(type='Clustered')

    elif OPTION == 4:

        import Algorithms.GA_direct_surrogate_NN.algo as algo
        from Algorithms.GA_direct_surrogate_NN.algo import ExplorationAnalysis
        algo.BOUNDS = BOUNDS

        for i in range(35):

            try:

                experiment_id = i
                results_path = f"Experiments/{experiment_id}/results.pkl"

                with open(results_path, 'rb') as f:
                    results = pickle.load(f)

                designs = results[100]['designs']
                designs2 = np.array([list(design) for design in designs])

                analyser = ExplorationAnalysis()

                metrics = analyser.calculate_three_key_metrics(designs2)

                print(metrics)

            except Exception as e:
                print(f"Failed to process experiment {i}: {e}")
                continue




