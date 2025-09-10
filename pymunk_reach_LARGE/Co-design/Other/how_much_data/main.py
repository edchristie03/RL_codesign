"""
Surrogate Sample Size Study

This script investigates how many training samples are needed to build
an effective surrogate model for the gripper co-design problem.

The study will:
1. Generate a large dataset of design-fitness pairs
2. Train surrogate models with increasing sample sizes
3. Evaluate prediction accuracy on held-out test sets
4. Visualize learning curves and sample efficiency
"""
import sys
import os

def add_project_root_to_path(levels_up=6):
    project_root = os.path.abspath(__file__)
    for _ in range(levels_up + 1):
        project_root = os.path.dirname(project_root)
    sys.path.insert(0, project_root)
    return project_root

add_project_root_to_path(4)

from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from pymunk_reach_LARGE.RL.environment import Environment
import random
import numpy as np
import pickle
import json

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
import time

warnings.filterwarnings('ignore')

shape_name, vertex = "Equi Triangle", [(-30, -30), (30, -30), (0, 30)]

# Study Parameters
TOTAL_DATASET_SIZE = 450  # Total designs to evaluate for the study
TEST_SET_SIZE = 50  # Hold out for final testing
SAMPLE_SIZES = [10, 20, 30, 40, 50, 75, 100, 150, 200]#, 300, 400]  # Sample sizes to test
N_RANDOM_SEEDS = 10  # Number of random seeds for each sample size
VALIDATION_SPLIT = 0.2  # Validation split for early stopping
MASTER_SEED = 42  # Master seed for reproducibility

# Design bounds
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
    'finger4_rotation_size': (1, 200),  # Will be scaled by /1000
    'x_action': (100, 1000),  # x position of the action point
    'y_action': (100, 1000)   # y position of the action point
}

# Neural Network Parameters
NN_HIDDEN_SIZES = [256, 128, 64]
NN_LEARNING_RATE = 1e-3
NN_BATCH_SIZE = 4
NN_EPOCHS = 800
NN_DROPOUT = 0.2
NN_ENSEMBLE_SIZE = 5  # Smaller ensemble for speed

def set_all_seeds(seed):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_random_seed(seed)  # Stable-baselines3 seed
    os.environ['PYTHONHASHSEED'] = str(seed)

class SurrogateNN(nn.Module):
    """Neural network for surrogate modeling"""

    def __init__(self, input_dim, hidden_sizes, dropout_rate=0.1):
        super(SurrogateNN, self).__init__()

        layers = []
        prev_size = input_dim

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class SurrogateEnsemble:
    """Ensemble of neural networks for uncertainty quantification"""

    def __init__(self, input_dim=5, hidden_sizes=[256, 128, 64], ensemble_size=3, dropout_rate=0.2):
        self.input_dim = input_dim
        self.hidden_sizes = hidden_sizes
        self.ensemble_size = ensemble_size
        self.dropout_rate = dropout_rate
        self.models = []
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for _ in range(ensemble_size):
            model = SurrogateNN(input_dim, hidden_sizes, dropout_rate)
            model.to(self.device)
            self.models.append(model)

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=800, batch_size=32, learning_rate=1e-3, verbose=False, seed=None):
        """Train ensemble with optional validation and reproducible seeding"""

        # Set seeds for reproducible training
        if seed is not None:
            set_all_seeds(seed)

        # Normalize data
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler_X.transform(X_val)
            y_val_scaled = self.scaler_y.transform(y_val.reshape(-1, 1)).flatten()
            use_validation = True
        else:
            use_validation = False

        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train_scaled).to(self.device)

        if use_validation:
            X_val_tensor = torch.FloatTensor(X_val_scaled).to(self.device)
            y_val_tensor = torch.FloatTensor(y_val_scaled).to(self.device)

        dataset = TensorDataset(X_train_tensor, y_train_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        for i, model in enumerate(self.models):
            if verbose:
                print(f"  Training ensemble model {i + 1}/{self.ensemble_size}")

            # Set different seed for each model in ensemble
            if seed is not None:
                model_seed = seed + i * 1000
                set_all_seeds(model_seed)

            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
            criterion = nn.MSELoss()
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)

            model.train()
            best_val_loss = float('inf')
            patience_counter = 0

            for epoch in range(epochs):
                # Training
                total_train_loss = 0
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    predictions = model(batch_X).flatten()
                    loss = criterion(predictions, batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    total_train_loss += loss.item()

                # Validation
                if use_validation:
                    model.eval()
                    with torch.no_grad():
                        val_predictions = model(X_val_tensor).flatten()
                        val_loss = criterion(val_predictions, y_val_tensor).item()
                    model.train()

                    scheduler.step(val_loss)

                    # Early stopping
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter > 30:
                            # print(f"Early stopping at epoch {epoch + 1}")
                            break

    def predict(self, X, return_std=True):
        """Make predictions with uncertainty estimation"""
        X_scaled = self.scaler_X.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)

        predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model(X_tensor).cpu().numpy().flatten()
                predictions.append(pred)

        predictions = np.array(predictions)
        mean_pred_scaled = np.mean(predictions, axis=0)
        std_pred_scaled = np.std(predictions, axis=0)

        # Denormalize
        mean_pred = self.scaler_y.inverse_transform(mean_pred_scaled.reshape(-1, 1)).flatten()

        if np.all(std_pred_scaled == 0):
            std_pred = np.ones_like(mean_pred) * 1000
        else:
            std_pred = std_pred_scaled * self.scaler_y.scale_[0]

        if return_std:
            return mean_pred, std_pred
        return mean_pred

class SampleSizeStudy:
    """Main class for conducting the sample size study"""

    def __init__(self, study_id):
        self.study_id = study_id
        self.dataset = []  # [(design, fitness), ...]
        self.results = {}  # Store results for each sample size
        self.designs_to_evaluate = [] # [(design), ...]

        # Create directories
        os.makedirs(f"Studies/{study_id}", exist_ok=True)
        os.makedirs(f"Studies/{study_id}/models", exist_ok=True)
        os.makedirs(f"Studies/{study_id}/data", exist_ok=True)

        # Set master seed for dataset generation
        set_all_seeds(MASTER_SEED)
        print(f"🌱 Set master seed to {MASTER_SEED} for reproducibility")

    def create_random_design(self, seed_offset=0):
        """Generate a random design vector with optional seed offset"""
        # Use seed offset for different designs while maintaining reproducibility
        temp_seed = MASTER_SEED + seed_offset
        np.random.seed(temp_seed)
        random.seed(temp_seed)

        design = tuple(round(random.uniform(*BOUNDS[param]), 0) for param in BOUNDS.keys())

        return design

    def train_and_evaluate_design(self, design_vector, design_id, training_seed=None):
        """Train a policy and evaluate fitness for a design with reproducible seeding"""
        print(f"  🔧 Evaluating design {design_id}: {design_vector}")

        # Set seed for this specific training run
        if training_seed is None:
            training_seed = MASTER_SEED + design_id * 100

        set_all_seeds(training_seed)

        N_ENVS = 8  # Slightly fewer envs for faster training
        policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

        def make_env(vertex, rank, design_vector, render=False):
            def _init():
                env = Environment(vertex, training=True, render_mode="human" if render else None,
                                  design_vector=design_vector)
                env = Monitor(env)

                return env
            return _init

        class SaveBestCallback(EvalCallback):
            def __init__(self, *args, vecnormalize, study_id, design_id, **kwargs):
                super().__init__(*args, **kwargs)
                self.vecnormalize = vecnormalize
                self.study_id = study_id
                self.design_id = design_id

            def _on_step(self) -> bool:
                old_reward = self.best_mean_reward
                continue_training = super()._on_step()

                if self.best_mean_reward > old_reward:
                    stats_dir = f"Studies/{self.study_id}/normalise_stats"
                    os.makedirs(stats_dir, exist_ok=True)
                    self.vecnormalize.save(f"{stats_dir}/design_{self.design_id}.pkl")

                return continue_training

        # Training environments
        train_env = SubprocVecEnv([make_env(vertex, i, design_vector) for i in range(N_ENVS)], start_method="spawn")
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False)
        train_env.seed(training_seed)

        # Evaluation environment
        eval_env = DummyVecEnv([make_env(vertex, 0, design_vector, render=False)])
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
        eval_env.obs_rms = train_env.obs_rms
        eval_env.seed(training_seed + 1000)

        models_dir = f"Studies/{self.study_id}/models/design_{design_id}"
        os.makedirs(models_dir, exist_ok=True)

        callback = SaveBestCallback(
            eval_env,
            vecnormalize=train_env,
            study_id=self.study_id,
            design_id=design_id,
            best_model_save_path=models_dir,
            n_eval_episodes=8,
            eval_freq=10000,
            deterministic=True,
            render=False,
            verbose=0,
        )

        # Train PPO model with seeded initialization
        model = PPO(
            "MlpPolicy",
            train_env,
            n_steps=256,
            batch_size=512,
            verbose=0,
            tensorboard_log=f"Studies/{self.study_id}/tensorboard/",
            policy_kwargs=policy_kwargs,
            ent_coef=0.05,
            learning_rate=1e-3,
            seed=training_seed,  # Seed the PPO model
        )

        model.learn(total_timesteps=3000000, callback=[callback])  # Slightly shorter training

        train_env.close()
        eval_env.close()

        # Final evaluation with seeded environment
        best_model = PPO.load(f"{models_dir}/best_model")

        test_env = DummyVecEnv([lambda: Environment(vertex, training=False, render_mode=None, design_vector=design_vector)])

        stats_path = f"Studies/{self.study_id}/normalise_stats/design_{design_id}.pkl"
        if os.path.exists(stats_path):
            test_env = VecNormalize.load(stats_path, test_env)
        else:
            test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

        test_env.training = False
        test_env.seed(training_seed + 2000)

        # Evaluation episodes
        returns = []
        N_EVAL = 8

        for ep in range(N_EVAL):
            obs = test_env.reset()
            done = False
            total_reward = 0.0

            while not done:
                action, _ = best_model.predict(obs, deterministic=True)
                obs, reward, done, info = test_env.step(action)
                total_reward += reward

            returns.append(total_reward)

        fitness = np.mean(returns)
        test_env.close()

        print(f"    ✅ Fitness: {fitness:.1f} (seed: {training_seed})")
        return fitness

    # def generate_dataset(self, old_id):
    #     """Generate the full dataset of design-fitness pairs"""
    #     print(f"=== Generating Dataset ({TOTAL_DATASET_SIZE} designs) ===")
    #
    #     ID = old_id
    #
    #     # Check if dataset already exists
    #     dataset_path = f"Studies/{ID}/data/{shape_name}_full_dataset.pkl"
    #     if os.path.exists(dataset_path):
    #         print("Loading existing dataset...")
    #         with open(dataset_path, 'rb') as f:
    #             self.dataset = pickle.load(f)
    #         print(f"Loaded {len(self.dataset)} existing design-fitness pairs")
    #     else:
    #         print("No existing dataset found. Starting fresh.")
    #         self.dataset = []
    #
    #     # Check if dataset is already complete
    #     if len(self.dataset) >= TOTAL_DATASET_SIZE:
    #         print(f"Dataset already complete with {len(self.dataset)} designs!")
    #         return
    #
    #     # Extract existing designs to avoid duplicates
    #     existing_designs = [design for design, fitness in self.dataset]
    #     print(f"Found {len(existing_designs)} existing designs")
    #
    #     # Generate remaining designs
    #     remaining_needed = TOTAL_DATASET_SIZE - len(self.dataset)
    #     print(f"Need to generate {remaining_needed} more designs")
    #
    #     designs = []
    #     count = len(existing_designs)  # Continue counting from where we left off
    #
    #     while len(designs) < remaining_needed:
    #         design = self.create_random_design(count)
    #         count += 1
    #         if design not in existing_designs and design not in designs:  # Avoid duplicates with both existing and new
    #             designs.append(design)
    #
    #     # Evaluate each new design
    #     start_time = time.time()
    #     for i, design in enumerate(designs):
    #         current_total = len(self.dataset) + 1
    #         print(
    #             f"Progress: {current_total}/{TOTAL_DATASET_SIZE} ({current_total / TOTAL_DATASET_SIZE * 100:.1f}%) - Evaluating new design {i + 1}/{len(designs)}")
    #
    #         fitness = self.train_and_evaluate_design(design, len(self.dataset) + i)
    #         self.dataset.append((design, fitness))
    #
    #         # Save progress periodically
    #         if (i + 1) % 10 == 0:
    #             with open(dataset_path, 'wb') as f:
    #                 pickle.dump(self.dataset, f)
    #             elapsed = time.time() - start_time
    #             print(f"    💾 Saved progress. Elapsed time: {elapsed / 3600:.1f} hours")
    #
    #     # Final save
    #     with open(dataset_path, 'wb') as f:
    #         pickle.dump(self.dataset, f)
    #
    #     elapsed = time.time() - start_time
    #     print(f"Dataset generation complete! Total time: {elapsed / 3600:.1f} hours")
    #     print(f"Final dataset contains {len(self.dataset)} design-fitness pairs")

    def generate_initial_samples(self):
        """Generate 100k samples, cluster them, and return cluster centers"""
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from collections import defaultdict

        print("=== Generating 100,000 initial samples ===")

        # Generate 100,000 random designs
        all_samples = []
        for i in range(100000):
            design = self.create_random_design(i)
            all_samples.append(design)

        samples_array = np.array(all_samples)

        # Standardize the features for clustering
        scaler = StandardScaler()
        samples_scaled = scaler.fit_transform(samples_array)

        # Cluster into INITIAL_SAMPLES clusters
        print(f"Clustering into {TOTAL_DATASET_SIZE} clusters...")
        kmeans = KMeans(n_clusters=TOTAL_DATASET_SIZE, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(samples_scaled)

        # Get cluster centers in original space
        cluster_centers_scaled = kmeans.cluster_centers_
        cluster_centers = scaler.inverse_transform(cluster_centers_scaled)

        # Round to integers and convert back to tuples
        diverse_designs = []
        for center in cluster_centers:
            # Round each parameter to nearest integer within bounds
            design = []
            for i, (param, (min_val, max_val)) in enumerate(BOUNDS.items()):
                value = int(round(np.clip(center[i], min_val, max_val)))
                design.append(value)
            diverse_designs.append(tuple(design))

        return diverse_designs

    def generate_dataset(self, old_id):
        """Generate the full dataset of design-fitness pairs"""
        print(f"=== Generating Dataset ({TOTAL_DATASET_SIZE} designs) ===")

        ID = old_id

        # Check if dataset already exists
        dataset_path = f"Studies/{ID}/data/{shape_name}_full_dataset.pkl"
        to_train_path = f"Studies/{ID}/data/{shape_name}_designs_to_train.pkl"

        if os.path.exists(dataset_path):
            print("Loading existing dataset...")
            with open(dataset_path, 'rb') as f:
                self.dataset = pickle.load(f)
            print(f"Loaded {len(self.dataset)} existing design-fitness pairs")

            with open(to_train_path, 'rb') as f:
                self.designs_to_evaluate = pickle.load(f)
            print(f"Loaded {len(self.designs_to_evaluate)} remaining designs to evaluate")

        else:
            print("No existing dataset found. Starting fresh.")
            self.dataset = []
            self.designs_to_evaluate = []

        # Check if dataset is already complete
        if len(self.dataset) >= TOTAL_DATASET_SIZE:
            print(f"Dataset already complete with {len(self.dataset)} designs!")
            return

        if not self.designs_to_evaluate:
            self.designs_to_evaluate = self.generate_initial_samples()

        print(f"Need to evaluate {len(self.designs_to_evaluate)} designs")

        # Evaluate each design
        for i, design in enumerate(self.designs_to_evaluate):
            current_total = len(self.dataset) + 1
            print(
                f"Progress: {current_total}/{TOTAL_DATASET_SIZE} - Evaluating new design {i + 1}/{len(self.designs_to_evaluate)}")

            fitness = self.train_and_evaluate_design(design, len(self.dataset) + i)
            self.dataset.append((design, fitness))
            self.designs_to_evaluate = self.designs_to_evaluate[1:]  # Remove evaluated design

            # Save progress periodically
            if (i + 1) % 10 == 0:
                with open(dataset_path, 'wb') as f:
                    pickle.dump(self.dataset, f)
                with open(to_train_path, 'wb') as f:
                    pickle.dump(self.designs_to_evaluate, f)


        # Final save
        with open(dataset_path, 'wb') as f:
            pickle.dump(self.dataset, f)


        print(f"Dataset generation complete!")
        print(f"Final dataset contains {len(self.dataset)} design-fitness pairs")

    def evaluate_sample_size(self, sample_size, seed):
        """Evaluate surrogate performance for a specific sample size and random seed"""
        print(f"  Evaluating sample size {sample_size} with seed {seed}")

        # Set random seed for reproducibility
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

        # Prepare data
        X = np.array([list(design) for design, _ in self.dataset])
        y = np.array([fitness for _, fitness in self.dataset])

        # Split into training pool and test set
        X_pool, X_test, y_pool, y_test = train_test_split(
            X, y, test_size=TEST_SET_SIZE, random_state=seed, stratify=None
        )

        # # Plot fitness distribution
        # plt.figure(figsize=(8, 5))
        # plt.hist(y_test, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        # plt.title(f'Test Fitness Distribution - Sample Size {sample_size} Seed: {seed}', fontsize=16)
        # plt.xlabel('Fitness', fontsize=14)
        # plt.ylabel('Number of Designs', fontsize=14)
        # plt.grid(axis='y', alpha=0.3)
        # plt.tight_layout()
        # plt.show()

        # Sample from training pool
        if sample_size >= len(X_pool):
            X_train_full = X_pool
            y_train_full = y_pool
        else:
            indices = np.random.choice(len(X_pool), sample_size, replace=False)
            X_train_full = X_pool[indices]
            y_train_full = y_pool[indices]

        # Further split training data for validation
        if len(X_train_full) > 5:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_full, y_train_full, test_size=VALIDATION_SPLIT, random_state=seed
            )
        else:
            X_train, y_train = X_train_full, y_train_full
            X_val, y_val = None, None

        # Train surrogate model
        surrogate = SurrogateEnsemble(
            input_dim=len(BOUNDS),
            hidden_sizes=NN_HIDDEN_SIZES,
            ensemble_size=NN_ENSEMBLE_SIZE,
            dropout_rate=NN_DROPOUT
        )

        # # Plot fitness distribution
        # plt.figure(figsize=(8, 5))
        # plt.hist(y_train, bins=30, color='blue', edgecolor='black', alpha=0.7)
        # plt.title(f'Train Fitness Distribution - Sample Size {sample_size} Seed: {seed}', fontsize=16)
        # plt.xlabel('Fitness', fontsize=14)
        # plt.ylabel('Number of Designs', fontsize=14)
        # plt.grid(axis='y', alpha=0.3)
        # plt.tight_layout()
        # plt.show()


        surrogate.fit(X_train, y_train, X_val, y_val,
                     epochs=NN_EPOCHS, batch_size=NN_BATCH_SIZE,
                     learning_rate=NN_LEARNING_RATE, verbose=False)

        # Evaluate on test set
        y_pred_test, y_std_test = surrogate.predict(X_test)

        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred_test)
        mae = mean_absolute_error(y_test, y_pred_test)
        r2 = r2_score(y_test, y_pred_test)

        # Relative error
        relative_errors = np.abs(y_test - y_pred_test) / np.maximum(y_test, 1)
        mean_relative_error = np.mean(relative_errors) * 100

        # Uncertainty calibration (how well uncertainty predicts error)
        actual_errors = np.abs(y_test - y_pred_test)
        uncertainty_correlation = np.corrcoef(y_std_test, actual_errors)[0, 1] if len(y_std_test) > 1 else 0

        results = {
            'sample_size': sample_size,
            'seed': seed,
            'n_train': len(X_train),
            'n_val': len(X_val) if X_val is not None else 0,
            'n_test': len(X_test),
            'mse': float(mse),  # Convert numpy.float32 to Python float
            'mae': float(mae),
            'r2': float(r2),
            'mean_relative_error': float(mean_relative_error),
            'mean_uncertainty': float(np.mean(y_std_test)),
            'uncertainty_correlation': float(uncertainty_correlation) if not np.isnan(uncertainty_correlation) else 0.0,
            'test_predictions': [float(x) for x in y_pred_test.tolist()],
            'test_actual': [float(x) for x in y_test.tolist()],
            'test_uncertainties': [float(x) for x in y_std_test.tolist()]
        }

        print(f"    Results: MAE={mae:.1f}, R²={r2:.3f}, Rel_Error={mean_relative_error:.1f}%")
        return results

    def run_sample_size_study(self, old_id):
        """Run the complete sample size study"""
        print("=== SAMPLE SIZE STUDY ===")

        # Generate dataset if needed
        self.generate_dataset(old_id)

        if len(self.dataset) < TOTAL_DATASET_SIZE:
            print(f"Warning: Only {len(self.dataset)} designs available, expected {TOTAL_DATASET_SIZE}")

        # Test each sample size with multiple random seeds
        all_results = []

        for sample_size in SAMPLE_SIZES:
            if sample_size > len(self.dataset) - TEST_SET_SIZE:
                print(f"Skipping sample size {sample_size} (larger than available data)")
                continue

            print(f"\n=== Testing Sample Size {sample_size} ===")

            for seed in range(N_RANDOM_SEEDS):
                try:
                    result = self.evaluate_sample_size(sample_size, seed)
                    all_results.append(result)
                except Exception as e:
                    print(f"  Error with sample size {sample_size}, seed {seed}: {e}")

        # Store results
        self.results = all_results

        # Save results
        results_path = f"Studies/{self.study_id}/data/sample_size_results.pkl"
        with open(results_path, 'wb') as f:
            pickle.dump(all_results, f)

        # Also save as JSON for easier analysis
        json_path = f"Studies/{self.study_id}/data/sample_size_results.json"
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)

        print(f"\n💾 Results saved to {results_path} and {json_path}")

        # Analyze and visualize results
        self.analyze_results()

    def analyze_results(self):
        """Analyze and visualize the sample size study results"""
        print("\n=== ANALYZING RESULTS ===")

        if not self.results:
            print("No results to analyze!")
            return

        # Group results by sample size
        sample_size_groups = {}
        for result in self.results:
            size = result['sample_size']
            if size not in sample_size_groups:
                sample_size_groups[size] = []
            sample_size_groups[size].append(result)

        # Calculate statistics for each sample size
        sample_sizes = sorted(sample_size_groups.keys())
        mean_mae = []
        std_mae = []
        mean_r2 = []
        std_r2 = []
        mean_rel_error = []
        std_rel_error = []

        print("Sample Size Analysis:")
        print("Size | MAE (±std) | R² (±std) | Rel Error % (±std)")
        print("-" * 55)

        for size in sample_sizes:
            results_for_size = sample_size_groups[size]

            maes = [r['mae'] for r in results_for_size]
            r2s = [r['r2'] for r in results_for_size]
            rel_errors = [r['mean_relative_error'] for r in results_for_size]

            mean_mae.append(np.mean(maes))
            std_mae.append(np.std(maes))
            mean_r2.append(np.mean(r2s))
            std_r2.append(np.std(r2s))
            mean_rel_error.append(np.mean(rel_errors))
            std_rel_error.append(np.std(rel_errors))

            print(f"{size:4d} | {np.mean(maes):8.1f} (±{np.std(maes):4.1f}) | "
                  f"{np.mean(r2s):6.3f} (±{np.std(r2s):5.3f}) | "
                  f"{np.mean(rel_errors):9.1f} (±{np.std(rel_errors):4.1f})")

        # Create visualizations
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f'Surrogate Sample Size Study - Study {self.study_id}', fontsize=16)

        # Plot 11: MAE vs Sample Size
        axes[0].errorbar(sample_sizes, mean_mae, yerr=std_mae, marker='o', capsize=5)
        axes[0].set_xlabel('Training Sample Size')
        axes[0].set_ylabel('Mean Absolute Error')
        axes[0].set_title('Prediction Error vs Sample Size')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xscale('linear')

        # Plot 2: R² vs Sample Size
        axes[1].errorbar(sample_sizes, mean_r2, yerr=std_r2, marker='s', color='green', capsize=5)
        axes[1].set_xlabel('Training Sample Size')
        axes[1].set_ylabel('R² Score')
        axes[1].set_title('Model Fit vs Sample Size')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xscale('linear')
        axes[1].axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='Good Fit Threshold')
        axes[1].legend()

        # Plot 3: Relative Error vs Sample Size
        axes[2].errorbar(sample_sizes, mean_rel_error, yerr=std_rel_error, marker='^', color='orange', capsize=5)
        axes[2].set_xlabel('Training Sample Size')
        axes[2].set_ylabel('Mean Relative Error (%)')
        axes[2].set_title('Relative Error vs Sample Size')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_xscale('linear')

        plt.tight_layout()

        # Save plot
        plot_path = f"Studies/{self.study_id}/sample_size_analysis.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Analysis plot saved to {plot_path}")
        plt.show()

        # Recommendations
        print(f"\n🎯 RECOMMENDATIONS:")

        # Find minimum sample size for good performance
        good_r2_threshold = 0.7
        good_samples = [size for size, r2 in zip(sample_sizes, mean_r2) if r2 >= good_r2_threshold]

        if good_samples:
            min_good_samples = min(good_samples)
            print(f"• Minimum samples for R² ≥ {good_r2_threshold}: {min_good_samples}")
        else:
            print(f"• No sample size achieved R² ≥ {good_r2_threshold}")

        # Find point of diminishing returns
        mae_improvements = [mean_mae[i] - mean_mae[i+1] for i in range(len(mean_mae)-1)]
        if mae_improvements:
            diminishing_point = sample_sizes[np.argmin(mae_improvements)]
            print(f"• Diminishing returns start around: {diminishing_point} samples")

        # Best overall performance
        best_idx = np.argmax(mean_r2)
        print(f"• Best performance: {sample_sizes[best_idx]} samples (R²={mean_r2[best_idx]:.3f}, MAE={mean_mae[best_idx]:.1f})")

        self.analyse_rank()

        return sample_size_groups

    def analyse_rank(self):
        """Analyze ranking performance using Spearman correlation across sample sizes"""
        from scipy.stats import spearmanr
        import pandas as pd

        print("\n=== RANKING ANALYSIS ===")

        if not self.results:
            print("No results to analyze!")
            return None

        # Group results by sample size
        sample_size_groups = {}
        for result in self.results:
            size = result['sample_size']
            if size not in sample_size_groups:
                sample_size_groups[size] = []
            sample_size_groups[size].append(result)

        # Calculate ranking statistics for each sample size
        ranking_stats = []
        sample_sizes = sorted(sample_size_groups.keys())

        print("Ranking Performance Analysis:")
        print("Size | Spearman ρ (±std) | Min ρ | Max ρ | Samples")
        print("-" * 55)

        for size in sample_sizes:
            results_for_size = sample_size_groups[size]
            spearman_correlations = []

            for result in results_for_size:
                actual = result['test_actual']
                predicted = result['test_predictions']

                if len(actual) > 1:  # Need at least 2 points for correlation
                    corr, p_value = spearmanr(actual, predicted)
                    if not np.isnan(corr):
                        spearman_correlations.append(corr)

            if spearman_correlations:
                mean_spearman = np.mean(spearman_correlations)
                std_spearman = np.std(spearman_correlations)
                min_spearman = np.min(spearman_correlations)
                max_spearman = np.max(spearman_correlations)

                ranking_stats.append({
                    'sample_size': size,
                    'mean_spearman': mean_spearman,
                    'std_spearman': std_spearman,
                    'min_spearman': min_spearman,
                    'max_spearman': max_spearman,
                    'n_samples': len(spearman_correlations),
                    'correlations': spearman_correlations
                })

                print(f"{size:4d} | {mean_spearman:8.3f} (±{std_spearman:5.3f}) | "
                      f"{min_spearman:6.3f} | {max_spearman:6.3f} | {len(spearman_correlations):3d}")
            else:
                print(f"{size:4d} | No valid correlations")

        if not ranking_stats:
            print("No valid ranking statistics computed!")
            return None

        # Create ranking visualization
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        # fig.suptitle(f'Ranking Performance Analysis - Study {self.study_id}', fontsize=18)

        # Extract data for plotting
        sizes = [stat['sample_size'] for stat in ranking_stats]
        mean_spearmans = [stat['mean_spearman'] for stat in ranking_stats]
        std_spearmans = [stat['std_spearman'] for stat in ranking_stats]
        min_spearmans = [stat['min_spearman'] for stat in ranking_stats]
        max_spearmans = [stat['max_spearman'] for stat in ranking_stats]

        # Plot: Mean Spearman correlation vs Sample Size
        ax.errorbar(sizes, mean_spearmans, yerr=std_spearmans,
                    marker='o', capsize=5, color='blue')
        ax.set_xlabel('Training Sample Size', fontsize=12)
        ax.set_ylabel('Spearman Rank Correlation', fontsize=12)
        ax.set_title('Mean Ranking Performance\n vs Sample Size', fontsize=12,  fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.7, label='Good Ranking (ρ=0.7)')
        ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Moderate Ranking (ρ=0.5)')
        ax.legend(fontsize=12)
        ax.set_ylim([0, 1.05])
        ax.tick_params(axis='both', which='major', labelsize=12)

        plt.tight_layout()

        # Save ranking plot
        ranking_plot_path = f"Studies/{self.study_id}/ranking_analysis.png"
        plt.savefig(ranking_plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Ranking analysis plot saved to {ranking_plot_path}")
        plt.show()

        # Advanced ranking statistics
        print(f"\n🎯 RANKING RECOMMENDATIONS:")

        # Find minimum sample size for good ranking performance
        good_ranking_threshold = 0.7
        good_ranking_samples = [stat['sample_size'] for stat in ranking_stats
                                if stat['mean_spearman'] >= good_ranking_threshold]

        if good_ranking_samples:
            min_good_ranking = min(good_ranking_samples)
            print(f"• Minimum samples for good ranking (ρ ≥ {good_ranking_threshold}): {min_good_ranking}")
        else:
            print(f"• No sample size achieved good ranking (ρ ≥ {good_ranking_threshold})")

        # Find point of diminishing returns for ranking
        if len(mean_spearmans) > 2:
            ranking_improvements = np.diff(mean_spearmans)
            diminishing_idx = np.argmin(ranking_improvements[1:]) + 1  # Skip first improvement
            diminishing_point = sizes[diminishing_idx]
            print(f"• Ranking improvements diminish after: {diminishing_point} samples")

        # Best ranking performance
        best_ranking_idx = np.argmax(mean_spearmans)
        best_ranking_size = sizes[best_ranking_idx]
        best_ranking_score = mean_spearmans[best_ranking_idx]
        print(f"• Best ranking performance: {best_ranking_size} samples (ρ = {best_ranking_score:.3f})")

        # Consistency analysis
        most_consistent_idx = np.argmin(std_spearmans)
        most_consistent_size = sizes[most_consistent_idx]
        most_consistent_std = std_spearmans[most_consistent_idx]
        print(f"• Most consistent ranking: {most_consistent_size} samples (std = {most_consistent_std:.3f})")

        # Save ranking statistics
        ranking_results_path = f"Studies/{self.study_id}/data/ranking_analysis.pkl"
        with open(ranking_results_path, 'wb') as f:
            pickle.dump(ranking_stats, f)

        # Also save as JSON
        ranking_json_path = f"Studies/{self.study_id}/data/ranking_analysis.json"
        # Convert numpy arrays to lists for JSON serialization
        ranking_stats_json = []
        for stat in ranking_stats:
            stat_copy = stat.copy()
            stat_copy['correlations'] = [float(x) for x in stat_copy['correlations']]
            for key in ['mean_spearman', 'std_spearman', 'min_spearman', 'max_spearman']:
                stat_copy[key] = float(stat_copy[key])
            ranking_stats_json.append(stat_copy)

        with open(ranking_json_path, 'w') as f:
            json.dump(ranking_stats_json, f, indent=2)

        print(f"💾 Ranking analysis saved to {ranking_results_path} and {ranking_json_path}")

        return ranking_stats

def load_and_analyze_study(study_id):
    """Load and analyze results from a completed study"""
    try:
        results_path = f"Studies/{study_id}/data/sample_size_results.pkl"
        with open(results_path, 'rb') as f:
            results = pickle.load(f)

        print(f"Loaded {len(results)} results from study {study_id}")

        # Create a temporary study object for analysis
        study = SampleSizeStudy(study_id)
        study.results = results
        study.analyze_results()

    except FileNotFoundError:
        print(f"No results found for study {study_id}")

def get_next_study_id():
    """Get the next study ID"""
    if not os.path.exists("Studies"):
        os.makedirs("Studies")
        return 1

    existing_ids = [int(f) for f in os.listdir("Studies") if f.isdigit()]
    return max(existing_ids, default=0) + 1

def get_dataset_from_surrogate_runs():

    dataset = []
    for run in range(9):

        surrogate_path = f'../../CMA_direct_surrogate_NN/Experiments/Comparisons/3/surrogate_run{run}/evolution_data/final_results.pkl'

        with open(surrogate_path, 'rb') as f:
            results = pickle.load(f)

        trained_designs_dict = results['trained_designs']

        for design in trained_designs_dict.keys():
            fitness = trained_designs_dict[design]['fitness']
            dataset.append((design, fitness))

    return dataset

def get_dataset_from_uniform_random():

    dataset = []
    random_path = f'../Random_Sampling/Experiments/Uniform'

    for f in os.listdir(random_path):
        if f.isdigit():
            new_path = os.path.join(random_path, f)

            final_path = os.path.join(new_path, 'results.pkl')

            with open(final_path, 'rb') as f:
                results_dict = pickle.load(f)

            for key in results_dict.keys():

                if key == 10:

                    design = results_dict[key]['designs']
                    fitness = results_dict[key]['fitnesses']

                    for i in range(len(design)):
                        design_i = design[i]
                        fitness_i = fitness[i]
                        dataset.append((design_i, fitness_i))

    return dataset

def load_and_analyse_two_studies(study_id1, study_id2, study1_label="Reach (High dimensions)", study2_label="Grasp (Low dimensions)"):
    """Load and analyze results from two completed studies, plotting them together for comparison"""

    def process_study_data(results):
        """Helper function to process study results into statistics"""
        if not results:
            return None

        # Group results by sample size
        sample_size_groups = {}
        for result in results:
            size = result['sample_size']
            if size not in sample_size_groups:
                sample_size_groups[size] = []
            sample_size_groups[size].append(result)

        # Calculate statistics for each sample size
        sample_sizes = sorted(sample_size_groups.keys())
        mean_mae, std_mae = [], []
        mean_r2, std_r2 = [], []
        mean_rel_error, std_rel_error = [], []
        mean_spearman, std_spearman = [], []

        for size in sample_sizes:
            results_for_size = sample_size_groups[size]

            maes = [r['mae'] for r in results_for_size]
            r2s = [r['r2'] for r in results_for_size]
            rel_errors = [r['mean_relative_error'] for r in results_for_size]

            mean_mae.append(np.mean(maes))
            std_mae.append(np.std(maes))
            mean_r2.append(np.mean(r2s))
            std_r2.append(np.std(r2s))
            mean_rel_error.append(np.mean(rel_errors))
            std_rel_error.append(np.std(rel_errors))

            # Calculate Spearman correlations
            spearman_correlations = []
            for result in results_for_size:
                actual = result['test_actual']
                predicted = result['test_predictions']
                if len(actual) > 1:
                    from scipy.stats import spearmanr
                    corr, p_value = spearmanr(actual, predicted)
                    if not np.isnan(corr):
                        spearman_correlations.append(corr)

            if spearman_correlations:
                mean_spearman.append(np.mean(spearman_correlations))
                std_spearman.append(np.std(spearman_correlations))
            else:
                mean_spearman.append(np.nan)
                std_spearman.append(np.nan)

        return {
            'sample_sizes': sample_sizes,
            'mean_mae': mean_mae, 'std_mae': std_mae,
            'mean_r2': mean_r2, 'std_r2': std_r2,
            'mean_rel_error': mean_rel_error, 'std_rel_error': std_rel_error,
            'mean_spearman': mean_spearman, 'std_spearman': std_spearman
        }

    # Load both studies
    results_path1 = f"Studies/2/data/sample_size_results.pkl"
    with open(results_path1, 'rb') as f:
        results1 = pickle.load(f)

    results_path2 = f"../../../../pymunk_experiments/gripper2/discrete_control/Co-design/Other/how_much_data/Studies/1/data/sample_size_results.pkl"
    with open(results_path2, 'rb') as f:
        results2 = pickle.load(f)



    if results1 is None or results2 is None:
        print("Failed to load one or both studies!")
        return

    # Process both studies
    data1 = process_study_data(results1)
    data2 = process_study_data(results2)

    if data1 is None or data2 is None:
        print("Failed to process one or both studies!")
        return

    print(f"\n=== COMPARING STUDIES: {study1_label} vs {study2_label} ===")

    # Create comparison visualizations - Only normalized metrics
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  # Optimized for LaTeX
    # fig.suptitle(f'Surrogate Model Performance Comparison', fontsize=14)

    # Plot 1: R² vs Sample Size
    axes[0].errorbar(data1['sample_sizes'], data1['mean_r2'], yerr=data1['std_r2'],
                     marker='o', capsize=4, label=study1_label, alpha=0.8, linewidth=2, markersize=6, color='blue')
    axes[0].errorbar(data2['sample_sizes'], data2['mean_r2'], yerr=data2['std_r2'],
                     marker='s', capsize=4, label=study2_label, alpha=0.8, linewidth=2, markersize=6, color='red')
    axes[0].set_xlabel('Training Sample Size', fontsize=12)
    axes[0].set_ylabel('R² Score', fontsize=12)
    axes[0].set_title('Model Fit vs Sample Size', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0.8, color='green', linestyle='--', alpha=0.7, label='Good Fit (R²=0.8)')
    axes[0].axhline(y=0.6, color='orange', linestyle='--', alpha=0.7, label='Moderate Fit (R²=0.6)')
    axes[0].legend(fontsize=10)
    axes[0].tick_params(axis='both', which='major', labelsize=10)
    axes[0].set_ylim([-0.1, 1.05])

    # Plot 2: Spearman Correlation vs Sample Size
    # Filter out NaN values for plotting
    valid_spearman1 = [(s, m, std) for s, m, std in
                       zip(data1['sample_sizes'], data1['mean_spearman'], data1['std_spearman']) if not np.isnan(m)]
    valid_spearman2 = [(s, m, std) for s, m, std in
                       zip(data2['sample_sizes'], data2['mean_spearman'], data2['std_spearman']) if not np.isnan(m)]

    if valid_spearman1:
        sizes1, means1, stds1 = zip(*valid_spearman1)
        axes[1].errorbar(sizes1, means1, yerr=stds1, marker='o', capsize=4,
                         label=study1_label, alpha=0.8, linewidth=2, markersize=6, color='blue')

    if valid_spearman2:
        sizes2, means2, stds2 = zip(*valid_spearman2)
        axes[1].errorbar(sizes2, means2, yerr=stds2, marker='s', capsize=4,
                         label=study2_label, alpha=0.8, linewidth=2, markersize=6, color='red')

    axes[1].set_xlabel('Training Sample Size', fontsize=12)
    axes[1].set_ylabel('Spearman Rank Correlation', fontsize=12)
    axes[1].set_title('Ranking Performance vs Sample Size', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0.8, color='green', linestyle='--', alpha=0.7, label='Excellent Ranking (ρ=0.8)')
    axes[1].axhline(y=0.6, color='orange', linestyle='--', alpha=0.7, label='Good Ranking (ρ=0.6)')
    axes[1].legend(fontsize=10)
    axes[1].set_ylim([-0.1, 1.05])
    axes[1].tick_params(axis='both', which='major', labelsize=10)

    plt.tight_layout()

    # Save comparison plot
    comparison_plot_path = f"Studies/comparison_{study_id1}_vs_{study_id2}_normalized.png"
    plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Normalized metrics comparison plot saved to {comparison_plot_path}")
    plt.show()

    # # Create comparison visualizations - Main Analysis (3 subplots)
    # fig, axes = plt.subplots(1, 3, figsize=(15, 5))  # Optimized for LaTeX
    # fig.suptitle(f'Surrogate Sample Size Study Comparison', fontsize=14)  # Reduced from 16
    #
    # # Plot 1: MAE vs Sample Size
    # axes[0].errorbar(data1['sample_sizes'], data1['mean_mae'], yerr=data1['std_mae'],
    #                  marker='o', capsize=4, label=study1_label, alpha=0.8)
    # axes[0].errorbar(data2['sample_sizes'], data2['mean_mae'], yerr=data2['std_mae'],
    #                  marker='s', capsize=4, label=study2_label, alpha=0.8)
    # axes[0].set_xlabel('Training Sample Size', fontsize=12)  # Reduced from default
    # axes[0].set_ylabel('Mean Absolute Error', fontsize=12)
    # axes[0].set_title('Prediction Error vs Sample Size', fontsize=13)
    # axes[0].grid(True, alpha=0.3)
    # axes[0].legend(fontsize=10)
    # axes[0].tick_params(axis='both', which='major', labelsize=10)
    #
    # # Plot 2: R² vs Sample Size
    # axes[1].errorbar(data1['sample_sizes'], data1['mean_r2'], yerr=data1['std_r2'],
    #                  marker='o', capsize=4, label=study1_label, alpha=0.8)
    # axes[1].errorbar(data2['sample_sizes'], data2['mean_r2'], yerr=data2['std_r2'],
    #                  marker='s', capsize=4, label=study2_label, alpha=0.8)
    # axes[1].set_xlabel('Training Sample Size', fontsize=12)
    # axes[1].set_ylabel('R² Score', fontsize=12)
    # axes[1].set_title('Model Fit vs Sample Size', fontsize=13)
    # axes[1].grid(True, alpha=0.3)
    # axes[1].axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='Good Fit Threshold')
    # axes[1].legend(fontsize=10)
    # axes[1].tick_params(axis='both', which='major', labelsize=10)
    #
    # # Plot 3: Relative Error vs Sample Size
    # axes[2].errorbar(data1['sample_sizes'], data1['mean_rel_error'], yerr=data1['std_rel_error'],
    #                  marker='o', capsize=4, label=study1_label, alpha=0.8)
    # axes[2].errorbar(data2['sample_sizes'], data2['mean_rel_error'], yerr=data2['std_rel_error'],
    #                  marker='s', capsize=4, label=study2_label, alpha=0.8)
    # axes[2].set_xlabel('Training Sample Size', fontsize=12)
    # axes[2].set_ylabel('Mean Relative Error (%)', fontsize=12)
    # axes[2].set_title('Relative Error vs Sample Size', fontsize=13)
    # axes[2].grid(True, alpha=0.3)
    # axes[2].legend(fontsize=10)
    # axes[2].tick_params(axis='both', which='major', labelsize=10)
    #
    # plt.tight_layout()
    #
    # # Save main comparison plot
    # comparison_plot_path = f"Studies/comparison_{study_id1}_vs_{study_id2}_analysis.png"
    # plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
    # print(f"📊 Main comparison plot saved to {comparison_plot_path}")
    # plt.show()
    #
    # # Create ranking comparison visualization
    # fig, ax = plt.subplots(1, 1, figsize=(8, 6))  # Optimized for LaTeX
    # fig.suptitle(f'Ranking Performance Comparison', fontsize=14)  # Reduced from 18
    #
    # # Filter out NaN values for plotting
    # valid_spearman1 = [(s, m, std) for s, m, std in
    #                    zip(data1['sample_sizes'], data1['mean_spearman'], data1['std_spearman']) if not np.isnan(m)]
    # valid_spearman2 = [(s, m, std) for s, m, std in
    #                    zip(data2['sample_sizes'], data2['mean_spearman'], data2['std_spearman']) if not np.isnan(m)]
    #
    # if valid_spearman1:
    #     sizes1, means1, stds1 = zip(*valid_spearman1)
    #     ax.errorbar(sizes1, means1, yerr=stds1, marker='o', capsize=4,
    #                 label=study1_label, alpha=0.8)
    #
    # if valid_spearman2:
    #     sizes2, means2, stds2 = zip(*valid_spearman2)
    #     ax.errorbar(sizes2, means2, yerr=stds2, marker='s', capsize=4,
    #                 label=study2_label, alpha=0.8)
    #
    # ax.set_xlabel('Training Sample Size', fontsize=12)  # Reduced from 14
    # ax.set_ylabel('Spearman Rank Correlation', fontsize=12)  # Reduced from 14
    # ax.set_title('Mean Ranking Performance vs Sample Size', fontsize=13)  # Reduced from 16
    # ax.grid(True, alpha=0.3)
    # ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.7, label='Good Ranking (ρ=0.7)')
    # ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Moderate Ranking (ρ=0.5)')
    # ax.legend(fontsize=10)  # Reduced from 12
    # ax.set_ylim([-0.3, 1.05])
    # ax.tick_params(axis='both', which='major', labelsize=10)  # Reduced from 12
    #
    # plt.tight_layout()
    #
    # # Save ranking comparison plot
    # ranking_comparison_path = f"Studies/comparison_{study_id1}_vs_{study_id2}_ranking.png"
    # plt.savefig(ranking_comparison_path, dpi=300, bbox_inches='tight')
    # print(f"📊 Ranking comparison plot saved to {ranking_comparison_path}")
    # plt.show()
    #
    # # Print comparison summary
    # print(f"\n🎯 COMPARISON SUMMARY:")
    # print(
    #     f"{study1_label} best R²: {max(data1['mean_r2']):.3f} at {data1['sample_sizes'][np.argmax(data1['mean_r2'])]} samples")
    # print(
    #     f"{study2_label} best R²: {max(data2['mean_r2']):.3f} at {data2['sample_sizes'][np.argmax(data2['mean_r2'])]} samples")
    #
    # if valid_spearman1:
    #     best_rank1_idx = np.argmax(means1)
    #     print(f"{study1_label} best ranking: ρ={means1[best_rank1_idx]:.3f} at {sizes1[best_rank1_idx]} samples")
    #
    # if valid_spearman2:
    #     best_rank2_idx = np.argmax(means2)
    #     print(f"{study2_label} best ranking: ρ={means2[best_rank2_idx]:.3f} at {sizes2[best_rank2_idx]} samples")

    return data1, data2

if __name__ == "__main__":
    # Choose what to run:
    OPTION = 4  # 1: Run new study,
                # 2: Analyze existing study
                # 3: Analyse incomplete study
                # 4: Plot fitness distribution
                # 5: Pull dataset from surrogate runs then test sample sizes
                # 6: Compare two studies
                # 7: Pull dataset from uniform random sampling then test sample sizes

    if OPTION == 1:
        study_id = 1 #get_next_study_id()
        print(f"Starting sample size study {study_id}")
        print(f"Will generate {TOTAL_DATASET_SIZE} designs and test sample sizes: {SAMPLE_SIZES}")

        study = SampleSizeStudy(study_id)
        study.run_sample_size_study(study_id)

        print(f"\nStudy {study_id} complete!")

    elif OPTION == 2:
        study_id = get_next_study_id() - 2
        if study_id < 1:
            print("No studies found. Run a study first.")
        else:
            print(f"Analyzing study {study_id}")
            load_and_analyze_study(study_id)

    elif OPTION == 3:
        study_id = 1

        results_path = f"Studies/{study_id}/data/Equi Triangle_full_dataset.pkl"
        with open(results_path, 'rb') as f:
            results = pickle.load(f)

        print(f"Loaded {len(results)} results from study {study_id}")
        print(results)


        # Create a temporary study object for analysis
        study = SampleSizeStudy(study_id)
        study.dataset = results

        all_results = []
        for sample_size in SAMPLE_SIZES:
            print(f"\n=== Testing Sample Size {sample_size} ===")
            for seed in range(N_RANDOM_SEEDS):
                try:
                    result = study.evaluate_sample_size(sample_size, seed)
                    all_results.append(result)
                except Exception as e:
                    print(f"  Error with sample size {sample_size}, seed {seed}: {e}")

        # Store results
        study.results = all_results
        study.analyze_results()

    elif OPTION == 4:

        study_id = 2

        results_path = f"Studies/{study_id}/data/Equi Triangle_full_dataset.pkl"
        with open(results_path, 'rb') as f:
            results = pickle.load(f)

        print(f"Loaded {len(results)} results from study {study_id}")
        fitnesses = [int(fitness) for _, fitness in results]

        # Plot fitness distribution
        plt.figure(figsize=(4, 4))  # smaller size so 3 fit in a row
        plt.hist(fitnesses, bins=30, color='blue', edgecolor='black', alpha=0.7)
        plt.title('Fitness Distribution', fontsize=12, fontweight='bold')  # smaller font
        plt.xlabel('Fitness', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()

    elif OPTION == 5:

        study_id = 2

        study = SampleSizeStudy(study_id)
        study.dataset = get_dataset_from_surrogate_runs()

        dataset_path = f"Studies/{study_id}/data/{shape_name}_full_dataset.pkl"
        to_train_path = f"Studies/{study_id}/data/{shape_name}_designs_to_train.pkl"
        with open(dataset_path, 'wb') as f:
            pickle.dump(study.dataset, f)
        with open(to_train_path, 'wb') as f:
            pickle.dump([], f)

        print(f"Pulled {len(study.dataset)} design-fitness pairs from surrogate runs")

        study.run_sample_size_study(study_id)

    elif OPTION == 6:

        _, _ = load_and_analyse_two_studies('Reach2', 'Grasp1' )

    elif OPTION == 7:

        study_id = 5

        study = SampleSizeStudy(study_id)
        study.dataset = get_dataset_from_uniform_random()

        print(f"Pulled {len(study.dataset)} design-fitness pairs from uniform random sampling")

        dataset_path = f"Studies/{study_id}/data/{shape_name}_full_dataset.pkl"
        to_train_path = f"Studies/{study_id}/data/{shape_name}_designs_to_train.pkl"
        with open(dataset_path, 'wb') as f:
            pickle.dump(study.dataset, f)
        with open(to_train_path, 'wb') as f:
            pickle.dump([], f)

        print(f"Pulled {len(study.dataset)} design-fitness pairs from surrogate runs")

        study.run_sample_size_study(study_id)


