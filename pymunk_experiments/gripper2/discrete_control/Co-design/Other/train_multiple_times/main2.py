import sys
import os

# Add project root to path (assuming script is in a subdirectory)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
sys.path.insert(0, project_root)

from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pymunk_experiments.gripper2.discrete_control.RL.environment import Environment
import random
import numpy as np
import json
import os
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import torch
import warnings

warnings.filterwarnings('ignore')

# Surrogate-based Co-Design Parameters
INITIAL_SAMPLES = 10000  # Initial design samples
K_CLUSTERS = 10  # Number of clusters
NUM_TRAINING_RUNS = 10

# Design vector bounds
BOUNDS = {
    'base_width': (50, 300),
    'left_finger_1': (30, 200),
    'right_finger_1': (30, 200),
    'left_finger_2': (30, 200),
    'right_finger_2': (30, 200)
}


def create_individual():
    """Create a random design vector within bounds"""
    design = (
        random.uniform(*BOUNDS['base_width']),
        random.uniform(*BOUNDS['left_finger_1']),
        random.uniform(*BOUNDS['right_finger_1']),
        random.uniform(*BOUNDS['left_finger_2']),
        random.uniform(*BOUNDS['right_finger_2'])
    )
    return tuple(round(x, 0) for x in design)

def train_policy(design_vector, experiment_id, shape_name, i, k, vertex, base_seed=42):
    """Train a PPO policy for a given design vector"""
    print(f"Training policy for {shape_name}, design {i}, run {k}: {design_vector}")

    # Set unique seed for this specific training run
    run_seed = base_seed + k
    set_seeds(run_seed)
    print(f"Using seed: {run_seed} for {shape_name}, design {i}, run {k}")

    N_ENVS = 8
    policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

    def make_env(vertex, rank, design_vector, render=False):
        def _init():
            # Set seed for each environment subprocess
            env_seed = run_seed + rank
            set_seeds(env_seed)  # Set seeds in the subprocess

            env = Environment(vertex, training=True, render_mode="human" if render else None,
                              design_vector=design_vector)
            env = Monitor(env)
            return env

        return _init

    class SaveBestWithStats(EvalCallback):
        def __init__(self, *args, vecnormalize, experiment_id, shape_name, i, k, **kwargs):
            super().__init__(*args, **kwargs)
            self.vecnormalize = vecnormalize
            self.experiment_id = experiment_id
            self.shape_name = shape_name
            self.i = i
            self.k = k

        def _on_step(self) -> bool:
            old_reward = self.best_mean_reward
            continue_training = super()._on_step()

            if self.best_mean_reward > old_reward:
                stats_dir = f"Experiments/{self.experiment_id}/normalise_stats"
                os.makedirs(stats_dir, exist_ok=True)
                self.vecnormalize.save(
                    f"{stats_dir}/vecnormalize_stats_{self.shape_name}_Design{self.i}_Run{self.k}.pkl")

            return continue_training

    # Training envs
    train_env = SubprocVecEnv([make_env(vertex, i, design_vector) for i in range(N_ENVS)], start_method="spawn")
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False)

    # Evaluation env for saving best model
    eval_env_fast = DummyVecEnv([make_env(vertex, 0, design_vector, render=False)])
    eval_env_fast = VecNormalize(eval_env_fast, norm_obs=True, norm_reward=False, training=False)
    eval_env_fast.obs_rms = train_env.obs_rms

    models_dir = f"Experiments/{experiment_id}/models/{shape_name}_Design{i}_Run{k}"
    os.makedirs(models_dir, exist_ok=True)

    best_ckpt = SaveBestWithStats(
        eval_env_fast,
        vecnormalize=train_env,
        experiment_id=experiment_id,
        shape_name=shape_name,
        i=i,
        k=k,
        best_model_save_path=models_dir,
        n_eval_episodes=10,
        eval_freq=10000,
        deterministic=True,
        render=False,
        verbose=0,
    )

    # Instantiate PPO with seed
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
        seed=run_seed,  # Set seed for the PPO model
    )

    model.learn(total_timesteps=3000000, callback=[best_ckpt])

    train_env.close()
    eval_env_fast.close()

    # Load the best model
    best_model = PPO.load(f"{models_dir}/best_model")
    return best_model

def evaluate_design(design_vector, policy_model, experiment_id, shape_name, i, k, vertex, base_seed=42):
    """Evaluate a design using a transferred policy"""
    print(f"Evaluating design for {shape_name}, design {i}, run {k}")

    # Use same seed as training for consistency, but offset for evaluation
    eval_seed = base_seed + k + 50000
    set_seeds(eval_seed)

    # Create test environment
    def make_eval_env():
        set_seeds(eval_seed)  # Set seeds before creating environment
        env = Environment(vertex, training=False, render_mode=None, design_vector=design_vector)
        return env

    test_env = DummyVecEnv([make_eval_env])

    # Load normalization stats from the cluster's training
    stats_path = f"Experiments/{experiment_id}/normalise_stats/vecnormalize_stats_{shape_name}_Design{i}_Run{k}.pkl"

    if os.path.exists(stats_path):
        test_env = VecNormalize.load(stats_path, test_env)
    else:
        test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

    test_env.training = False

    # Run evaluation episodes
    N = 10
    returns = []
    success_count = 0

    for ep in range(N):
        obs = test_env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action, _ = policy_model.predict(obs, deterministic=True)
            obs, reward, done, info = test_env.step(action)
            total_reward += reward[0] if isinstance(reward, np.ndarray) else reward

            if info[0].get('success', False):
                success_count += 1

        returns.append(total_reward)

    avg_return = np.mean(returns)
    success_rate = success_count / N
    fitness = avg_return

    test_env.close()
    return fitness, success_rate

def cluster():
    """Sample initial designs, cluster them, and train policies on centroids"""
    print("=== Step 1: Cluster & Policy Prep ===")

    # Sample initial designs
    initial_designs = [create_individual() for _ in range(INITIAL_SAMPLES)]
    print(f"Generated {len(initial_designs)} initial designs")

    # Cluster designs using K-means
    design_array = np.array(initial_designs)
    kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(design_array)
    centroids = kmeans.cluster_centers_

    # Round centroids to valid design vectors
    centroids = [tuple(int(x) for x in centroid) for centroid in centroids]

    return centroids

def get_next_experiment_id():
    """Get the next experiment ID based on existing directories"""
    if not os.path.exists("Experiments"):
        os.makedirs("Experiments")
        return 1

    existing_ids = [int(f) for f in os.listdir("Experiments") if f.isdigit()]
    return max(existing_ids, default=0) + 1

def save_results(results, experiment_id):
    """Save results to JSON file"""
    results_dir = f"Experiments/{experiment_id}/results"
    os.makedirs(results_dir, exist_ok=True)

    with open(f"{results_dir}/experiment_results.json", 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {results_dir}/experiment_results.json")

def plot_results(results, experiment_id):
    """Plot mean and std of fitness and success rate for each design across all shapes"""
    results_dir = f"Experiments/{experiment_id}/results"
    os.makedirs(results_dir, exist_ok=True)

    # Create subplots for each shape
    shapes = list(results.keys())
    fig, axes = plt.subplots(2, len(shapes), figsize=(5 * len(shapes), 10))

    if len(shapes) == 1:
        axes = axes.reshape(-1, 1)

    for shape_idx, shape_name in enumerate(shapes):
        shape_data = results[shape_name]
        designs = list(shape_data.keys())

        # Calculate means and stds
        fitness_means = []
        fitness_stds = []
        success_means = []
        success_stds = []

        for design in designs:
            design_data = shape_data[design]
            fitness_values = [run_data['fitness'] for run_data in design_data['runs']]
            success_values = [run_data['success_rate'] for run_data in design_data['runs']]

            fitness_means.append(np.mean(fitness_values))
            fitness_stds.append(np.std(fitness_values))
            success_means.append(np.mean(success_values))
            success_stds.append(np.std(success_values))

        design_indices = range(len(designs))

        # Plot fitness
        axes[0, shape_idx].errorbar(design_indices, fitness_means, yerr=fitness_stds,
                                    marker='o', capsize=5, capthick=2)
        axes[0, shape_idx].set_title(f'{shape_name} - Fitness')
        axes[0, shape_idx].set_xlabel('Design Index')
        axes[0, shape_idx].set_ylabel('Fitness')
        axes[0, shape_idx].set_xticks(design_indices)  # Force integer ticks only
        axes[0, shape_idx].grid(True, alpha=0.3)

        # Plot success rate
        axes[1, shape_idx].errorbar(design_indices, success_means, yerr=success_stds,
                                    marker='s', capsize=5, capthick=2, color='orange')
        axes[1, shape_idx].set_title(f'{shape_name} - Success Rate')
        axes[1, shape_idx].set_xlabel('Design Index')
        axes[1, shape_idx].set_ylabel('Success Rate')
        axes[1, shape_idx].set_xticks(design_indices)  # Force integer ticks only
        axes[1, shape_idx].set_ylim(0, 1)
        axes[1, shape_idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/results_plot.png", dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Plots saved to {results_dir}/results_plot.png")

def plot_results_only_square(results, experiment_id):
    """Plot mean and std of fitness and success rate for square design only"""
    results_dir = f"Experiments/{experiment_id}/results"
    os.makedirs(results_dir, exist_ok=True)

    # Extract only square results
    if 'Square' not in results:
        print("Warning: No 'square' results found in data")
        return

    square_data = results['Square']
    designs = list(square_data.keys())

    # Calculate means and stds for square designs
    fitness_means = []
    fitness_stds = []
    success_means = []
    success_stds = []

    for design in designs:
        design_data = square_data[design]
        fitness_values = [run_data['fitness'] for run_data in design_data['runs']]
        success_values = [run_data['success_rate'] for run_data in design_data['runs']]

        fitness_means.append(np.mean(fitness_values))
        fitness_stds.append(np.std(fitness_values))
        success_means.append(np.mean(success_values))
        success_stds.append(np.std(success_values))

    design_indices = range(len(designs))

    # Create subplots: fitness on left, success rate on right
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Plot fitness (left)
    axes[0].errorbar(design_indices, fitness_means, yerr=fitness_stds,
                     marker='o', capsize=5, capthick=2)
    axes[0].set_title('Square - Fitness', fontweight='bold', fontsize=20)
    axes[0].set_xlabel('Design Index', fontsize=20)
    axes[0].set_ylabel('Fitness', fontsize=20)
    axes[0].set_xticks(design_indices)
    axes[0].tick_params(axis='both', which='major', labelsize=20)
    axes[0].grid(True, alpha=0.3)

    # Plot success rate (right)
    axes[1].errorbar(design_indices, success_means, yerr=success_stds,
                     marker='s', capsize=5, capthick=2, color='orange')
    axes[1].set_title('Square - Success Rate', fontweight='bold', fontsize=20)
    axes[1].set_xlabel('Design', fontsize=20)
    axes[1].set_ylabel('Success Rate', fontsize=20)
    axes[1].set_xticks(design_indices)
    axes[1].set_ylim(0, 1)
    axes[1].tick_params(axis='both', which='major', labelsize=20)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/square_results_plot.png", dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Square plots saved to {results_dir}/square_results_plot.png")

def plot_results_square_fitness_only(results, experiment_id):
    """Plot mean and std of fitness for square design only - optimized for LaTeX"""
    results_dir = f"Experiments/{experiment_id}/results"
    os.makedirs(results_dir, exist_ok=True)

    # Extract only square results
    if 'Square' not in results:
        print("Warning: No 'square' results found in data")
        return

    square_data = results['Square']
    designs = list(square_data.keys())

    # Calculate means and stds for square designs
    fitness_means = []
    fitness_stds = []

    for design in designs:
        design_data = square_data[design]
        fitness_values = [run_data['fitness'] for run_data in design_data['runs']]

        fitness_means.append(np.mean(fitness_values))
        fitness_stds.append(np.std(fitness_values))

    design_indices = range(len(designs))

    # Create single plot optimized for LaTeX
    fig, ax = plt.subplots(1, 1, figsize=(6, 4.5))

    # Plot fitness
    ax.errorbar(design_indices, fitness_means, yerr=fitness_stds,
                marker='o', capsize=4, capthick=2, linewidth=2, markersize=6)
    ax.set_title('Fitness for 10 Different Designs Each \n Averaged over 10 Seeded Training Runs', fontweight='bold', fontsize=14)  # Reduced from 20
    ax.set_xlabel('Design Index', fontsize=13)  # Reduced from 20
    ax.set_ylabel('Fitness', fontsize=13)  # Reduced from 20
    ax.set_xticks(design_indices)
    ax.tick_params(axis='both', which='major', labelsize=11)  # Reduced from 20
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/square_fitness_only_plot.png", dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Square fitness plot saved to {results_dir}/square_fitness_only_plot.png")

def set_seeds(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Set OpenMP threads to 1 for reproducibility (optional)
    os.environ['OMP_NUM_THREADS'] = '1'

def main(experiment_id, seed=42):
    """Main function to run the experiment"""
    # Set seeds for reproducible clustering and design generation
    set_seeds(seed)
    designs = cluster()

    shape_vertices = {
        # "Circle": [],
        # "Square": [(-30, -30), (30, -30), (30, 30), (-30, 30)],
        # "RA_triangle": [(-30, -30), (30, -30), (30, 30)],
        "Equi_Triangle": [(-30, -30), (30, -30), (0, 30)]
    }

    # Initialize results dictionary
    results = {}

    for shape_name, vertex in shape_vertices.items():
        print(f"\n=== Processing Shape: {shape_name} ===")
        results[shape_name] = {}

        # For each design
        for i, design in enumerate(designs):
            print(f"\n--- Processing Design {i}: {design} ---")
            results[shape_name][f"design_{i}"] = {
                "design_vector": design,
                "runs": []
            }

            # Train and evaluate multiple times
            for k in range(NUM_TRAINING_RUNS):
                print(f"\nRun {k + 1}/{NUM_TRAINING_RUNS}")

                # Train policy on centroid and evaluate
                policy = train_policy(design, experiment_id, shape_name, i, k, vertex, seed)

                fitness, success_rate = evaluate_design(design, policy, experiment_id,
                                                        shape_name, i, k, vertex, seed)

                # Store results
                run_data = {
                    "run": k,
                    "fitness": float(fitness),
                    "success_rate": float(success_rate)
                }
                results[shape_name][f"design_{i}"]["runs"].append(run_data)

                print(f"Run {k} - Fitness: {fitness:.3f}, Success Rate: {success_rate:.3f}")



        # Save intermediate results after each shape
        save_results(results, experiment_id)

    # Final save and plotting
    save_results(results, experiment_id)
    plot_results(results, experiment_id)

    # Print summary statistics
    print("\n=== EXPERIMENT SUMMARY ===")
    for shape_name in results:
        print(f"\n{shape_name}:")
        for design_key in results[shape_name]:
            design_data = results[shape_name][design_key]
            runs = design_data["runs"]
            if runs:
                fitness_values = [run["fitness"] for run in runs if "error" not in run]
                success_values = [run["success_rate"] for run in runs if "error" not in run]

                if fitness_values:
                    print(f"  {design_key}: Fitness = {np.mean(fitness_values):.3f} ± {np.std(fitness_values):.3f}, "
                          f"Success = {np.mean(success_values):.3f} ± {np.std(success_values):.3f}")
                else:
                    print(f"  {design_key}: All runs failed")


if __name__ == "__main__":


    # # Get experiment ID
    # experiment_id = 1 #get_next_experiment_id()
    # print(f"Starting experiment {experiment_id}")
    #
    # # Set master seed for reproducibility
    # MASTER_SEED = 42  # Change this value to get different but reproducible results
    # main(experiment_id, MASTER_SEED)

    # Get experiment ID from file
    experiment_id = 1
    results_dir = f"Experiments/{experiment_id}/results"

    with open(f"{results_dir}/experiment_results_circle.json", 'r') as f:
        results = json.load(f)



    plot_results_square_fitness_only(results, experiment_id)