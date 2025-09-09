import sys
import os

def add_project_root_to_path(levels_up=6):
    project_root = os.path.abspath(__file__)
    for _ in range(levels_up + 1):
        project_root = os.path.dirname(project_root)
    sys.path.insert(0, project_root)
    return project_root

add_project_root_to_path(4)

from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pymunk_experiments_tunnel_LARGE.RL.environment import Environment
import random
import numpy as np
import json
import os
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import torch
import warnings

warnings.filterwarnings('ignore')

vertex = [(-30, -30), (30, -30), (0, 30)]
NUM_TRAINING_RUNS = 10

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

def plot_results(experiment_id, results=None):
    """Plot mean and std of fitness and success rate for each design"""

    results_dir = f"Experiments/{experiment_id}/results"

    if results is None:
        with open(f"{results_dir}/experiment_results.json", 'r') as f:
            results = json.load(f)

    # Get design data
    designs = list(results.keys())

    # Calculate means and stds for each design
    fitness_means = []
    fitness_stds = []

    for design_key in designs:
        design_data = results[design_key]
        fitness_values = [run_data['fitness'] for run_data in design_data['runs']]

        fitness_means.append(np.mean(fitness_values))
        fitness_stds.append(np.std(fitness_values))


    design_indices = range(len(designs))
    design_labels = [f"{i+1}" for i in range(len(designs))]

    # Create plots optimized for LaTeX
    fig, (ax1) = plt.subplots(1, 1, figsize=(6, 4.5))

    # Plot fitness
    ax1.errorbar(design_indices, fitness_means, yerr=fitness_stds,
                 marker='o', capsize=4, capthick=2, linewidth=2, markersize=6)  # Reduced markersize and capsize
    ax1.set_title('Fitness for 10 Different Designs Each \n Averaged over 10 Seeded Training Runs',
                  fontsize=14, fontweight='bold')  # Reduced from 20
    ax1.set_xlabel('Design', fontsize=13)  # Reduced from 20
    ax1.set_ylabel('Fitness (Mean Reward)', fontsize=13)  # Reduced from 20
    ax1.tick_params(axis='both', which='major', labelsize=11)  # Reduced from 20
    ax1.set_xticks(design_indices)
    ax1.set_xticklabels(design_labels, rotation=0)
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/results_plot.png", dpi=300, bbox_inches='tight')
    plt.show()

def set_all_seeds(seed):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def main(experiment_id, seed=42):
    """Main function to run the experiment"""
    # Set seeds for reproducible clustering and design generation
    set_all_seeds(seed)

    designs = [ (334, 221, 101, 63, 100, 12, 6, 12, 1, 114, 134, 21, 90, 453, 424),
                (400, 220, 371, 171, 107, 29, 15, 10, 3, 104, 1, 107, 200, 197, 647),
                (400, 195, 301, 174, 30, 29, 9, 12, 3, 54, 14, 51, 161, 339, 778),
                (400, 303, 333, 134, 30, 30, 11, 14, 1, 2, 1, 94, 194, 259, 845),
                (281, 270, 101, 157, 100, 12, 21, 16, 1, 98, 134, 21, 90, 433, 903),
                (257, 153, 101, 270, 201, 12, 14, 16, 1, 64, 14, 1, 200, 681, 1000),
                (317, 380, 199, 225, 202, 17, 23, 11, 1, 65, 129, 74, 152, 580, 777),
                (286, 158, 101, 270, 290, 12, 11, 18, 1, 164, 1, 1, 200, 750, 1000),
                (257, 144, 101, 150, 201, 12, 21, 16, 9, 102, 66, 95, 111, 433, 416),
                (140, 149, 103, 148, 113, 18, 11, 15, 20, 101, 88, 104, 106, 366, 395) ]

    # Initialize results dictionary
    results = {}

    # For each design
    for i, design in enumerate(designs):
        print(f"\n--- Processing Design {i}: {design} ---")
        results[f"design_{i}"] = {"design_vector": design, "runs": []}

        # Train and evaluate multiple times
        for k in range(NUM_TRAINING_RUNS):
            print(f"\nRun {k + 1}/{NUM_TRAINING_RUNS}")

            # Train and evaluate policy
            fitness = train_single_design(design, experiment_id, i, NUM_TRAINING_RUNS, seed + k)

            # Store results
            run_data = {"run": k, "fitness": float(fitness)}
            results[f"design_{i}"]["runs"].append(run_data)

            print(f"Run {k} - Fitness: {fitness:.3f}")

        # Save intermediate results after each shape
        save_results(results, experiment_id)

    # Final save and plotting
    save_results(results, experiment_id)
    plot_results(results, experiment_id)


if __name__ == "__main__":


    # Get experiment ID
    experiment_id = 1 #get_next_experiment_id()
    print(f"Starting experiment {experiment_id}")

    plot_results(experiment_id)

    # # Set master seed for reproducibility
    # MASTER_SEED = 42  # Change this value to get different but reproducible results
    # main(experiment_id, MASTER_SEED)

