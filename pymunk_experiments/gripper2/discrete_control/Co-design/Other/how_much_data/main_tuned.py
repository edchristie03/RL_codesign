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


add_project_root_to_path(6)

from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from pymunk_experiments.gripper2.discrete_control.RL.environment import Environment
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

shape_name, vertex = "Square", [(-30, -30), (30, -30), (30, 30), (-30, 30)]

# Study Parameters
TOTAL_DATASET_SIZE = 400  # Total designs to evaluate for the study
TEST_SET_SIZE = 50  # Hold out for final testing
SAMPLE_SIZES = [10, 20, 30, 50, 75, 100, 150, 200, 300, 400]  # Sample sizes to test
N_RANDOM_SEEDS = 10  # Number of random seeds for each sample size
VALIDATION_SPLIT = 0.2  # Validation split for early stopping
MASTER_SEED = 42  # Master seed for reproducibility

# Design bounds
BOUNDS = {
    'base_width': (50, 300),
    'left_finger_1': (30, 200),
    'right_finger_1': (30, 200),
    'left_finger_2': (30, 200),
    'right_finger_2': (30, 200)
}

# Neural Network Parameters (Default - will be tuned)
NN_HIDDEN_SIZES = [256, 128, 64]
NN_LEARNING_RATE = 1e-3
NN_BATCH_SIZE = 32
NN_EPOCHS = 800
NN_DROPOUT = 0.2
NN_ENSEMBLE_SIZE = 5  # Fixed, not tuned

# Hyperparameter Search Spaces for Tuning
HYPERPARAM_SEARCH_SPACES = {
    'hidden_sizes': [
        [128, 64],
        [256, 128],
        [256, 128, 64],
        [512, 256, 128],
        [256, 256, 128, 64]
    ],
    'learning_rate': [5e-4, 1e-3, 2e-3, 5e-3],
    'dropout': [0.1, 0.2, 0.3, 0.4],
    'batch_size': [16, 32, 64],
    'epochs': [400, 600, 800, 1000]
}

# Tuning configuration
TUNING_SAMPLE_SIZE = 300  # Sample size to use for hyperparameter tuning
TUNING_N_TRIALS = 10  # Number of random seeds to average over during tuning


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

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=800, batch_size=32, learning_rate=1e-3,
            verbose=False, seed=None):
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
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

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


class HyperparameterTuner:
    """Class for hyperparameter tuning using sequential search"""

    def __init__(self, dataset, tuning_sample_size=100, n_trials=3):
        self.dataset = dataset
        self.tuning_sample_size = tuning_sample_size
        self.n_trials = n_trials

        # Initialize with default parameters
        self.best_params = {
            'hidden_sizes': NN_HIDDEN_SIZES,
            'learning_rate': NN_LEARNING_RATE,
            'dropout': NN_DROPOUT,
            'batch_size': NN_BATCH_SIZE,
            'epochs': NN_EPOCHS
        }

        self.tuning_history = []

    def evaluate_hyperparameters(self, params, seed=42):
        """Evaluate a set of hyperparameters and return MAE"""

        # Set seed for reproducibility
        set_all_seeds(seed)

        # Prepare data
        X = np.array([list(design) for design, _ in self.dataset])
        y = np.array([fitness for _, fitness in self.dataset])

        # Split data
        X_pool, X_test, y_pool, y_test = train_test_split(
            X, y, test_size=TEST_SET_SIZE, random_state=seed
        )

        # Sample training data
        if self.tuning_sample_size >= len(X_pool):
            X_train_full = X_pool
            y_train_full = y_pool
        else:
            indices = np.random.choice(len(X_pool), self.tuning_sample_size, replace=False)
            X_train_full = X_pool[indices]
            y_train_full = y_pool[indices]

        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=VALIDATION_SPLIT, random_state=seed
        )

        # Train model with given parameters
        surrogate = SurrogateEnsemble(
            input_dim=5,
            hidden_sizes=params['hidden_sizes'],
            ensemble_size=NN_ENSEMBLE_SIZE,
            dropout_rate=params['dropout']
        )

        surrogate.fit(
            X_train, y_train, X_val, y_val,
            epochs=params['epochs'],
            batch_size=params['batch_size'],
            learning_rate=params['learning_rate'],
            verbose=False,
            seed=seed
        )

        # Evaluate on test set
        y_pred, _ = surrogate.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)

        return mae

    def tune_sequential(self, param_order=None):
        """Perform sequential hyperparameter tuning"""

        if param_order is None:
            param_order = ['hidden_sizes', 'learning_rate', 'dropout', 'batch_size', 'epochs']

        print("\n=== HYPERPARAMETER TUNING ===")
        print(f"Using sample size: {self.tuning_sample_size}")
        print(f"Number of trials per configuration: {self.n_trials}")

        start_time = time.time()

        # Tune each parameter sequentially
        for param_name in param_order:
            print(f"\n📊 Tuning {param_name}...")

            param_values = HYPERPARAM_SEARCH_SPACES[param_name]
            best_value = None
            best_score = float('inf')

            results_for_param = []

            for value in param_values:
                # Create parameter set with current best parameters
                test_params = self.best_params.copy()
                test_params[param_name] = value

                # Evaluate with multiple seeds
                scores = []
                for trial_seed in range(self.n_trials):
                    mae = self.evaluate_hyperparameters(test_params, seed=42 + trial_seed)
                    scores.append(mae)

                mean_mae = np.mean(scores)
                std_mae = np.std(scores)

                results_for_param.append({
                    'value': value if param_name != 'hidden_sizes' else str(value),
                    'mean_mae': mean_mae,
                    'std_mae': std_mae,
                    'scores': scores
                })

                print(f"  {param_name}={value if param_name != 'hidden_sizes' else str(value)}: "
                      f"MAE={mean_mae:.2f} (±{std_mae:.2f})")

                if mean_mae < best_score:
                    best_score = mean_mae
                    best_value = value

            # Update best parameters
            self.best_params[param_name] = best_value
            print(f"  ✅ Best {param_name}: {best_value if param_name != 'hidden_sizes' else str(best_value)}")

            # Store tuning history
            self.tuning_history.append({
                'parameter': param_name,
                'results': results_for_param,
                'best_value': best_value if param_name != 'hidden_sizes' else str(best_value),
                'best_score': best_score
            })

        elapsed = time.time() - start_time
        print(f"\n✅ Tuning complete! Time: {elapsed / 60:.1f} minutes")

        print("\n🎯 BEST HYPERPARAMETERS:")
        for param, value in self.best_params.items():
            print(f"  {param}: {value}")

        return self.best_params

    def save_tuning_results(self, filepath):
        """Save tuning results to JSON file"""

        # Convert hidden_sizes to string for JSON serialization
        params_for_json = self.best_params.copy()
        params_for_json['hidden_sizes'] = str(params_for_json['hidden_sizes'])

        results = {
            'best_parameters': params_for_json,
            'tuning_sample_size': self.tuning_sample_size,
            'n_trials': self.n_trials,
            'tuning_history': self.tuning_history,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }

        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"💾 Tuning results saved to {filepath}")


class SampleSizeStudy:
    """Main class for conducting the sample size study"""

    def __init__(self, study_id, hyperparameters=None):
        self.study_id = study_id
        self.dataset = []  # [(design, fitness), ...]
        self.results = {}  # Store results for each sample size

        # Use provided hyperparameters or defaults
        if hyperparameters:
            self.hyperparameters = hyperparameters
        else:
            self.hyperparameters = {
                'hidden_sizes': NN_HIDDEN_SIZES,
                'learning_rate': NN_LEARNING_RATE,
                'dropout': NN_DROPOUT,
                'batch_size': NN_BATCH_SIZE,
                'epochs': NN_EPOCHS
            }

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

        design = tuple(
            round(random.uniform(*BOUNDS[param]), 0)
            for param in ['base_width', 'left_finger_1', 'right_finger_1', 'left_finger_2', 'right_finger_2']
        )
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

        test_env = DummyVecEnv(
            [lambda: Environment(vertex, training=False, render_mode=None, design_vector=design_vector)])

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

    def generate_dataset(self, old_id):
        """Generate the full dataset of design-fitness pairs"""
        print(f"=== Generating Dataset ({TOTAL_DATASET_SIZE} designs) ===")

        ID = old_id

        # Check if dataset already exists
        dataset_path = f"Studies/{ID}/data/{shape_name}_full_dataset.pkl"
        if os.path.exists(dataset_path):
            print("Loading existing dataset...")
            with open(dataset_path, 'rb') as f:
                self.dataset = pickle.load(f)
            print(f"Loaded {len(self.dataset)} existing design-fitness pairs")
        else:
            print("No existing dataset found. Starting fresh.")
            self.dataset = []

        # Check if dataset is already complete
        if len(self.dataset) >= TOTAL_DATASET_SIZE:
            print(f"Dataset already complete with {len(self.dataset)} designs!")
            return

        # Extract existing designs to avoid duplicates
        existing_designs = [design for design, fitness in self.dataset]
        print(f"Found {len(existing_designs)} existing designs")

        # Generate remaining designs
        remaining_needed = TOTAL_DATASET_SIZE - len(self.dataset)
        print(f"Need to generate {remaining_needed} more designs")

        designs = []
        count = len(existing_designs)  # Continue counting from where we left off

        while len(designs) < remaining_needed:
            design = self.create_random_design(count)
            count += 1
            if design not in existing_designs and design not in designs:  # Avoid duplicates with both existing and new
                designs.append(design)

        # Evaluate each new design
        start_time = time.time()
        for i, design in enumerate(designs):
            current_total = len(self.dataset) + 1
            print(
                f"Progress: {current_total}/{TOTAL_DATASET_SIZE} ({current_total / TOTAL_DATASET_SIZE * 100:.1f}%) - Evaluating new design {i + 1}/{len(designs)}")

            fitness = self.train_and_evaluate_design(design, len(self.dataset) + i)
            self.dataset.append((design, fitness))

            # Save progress periodically
            if (i + 1) % 10 == 0:
                with open(dataset_path, 'wb') as f:
                    pickle.dump(self.dataset, f)
                elapsed = time.time() - start_time
                print(f"    💾 Saved progress. Elapsed time: {elapsed / 3600:.1f} hours")

        # Final save
        with open(dataset_path, 'wb') as f:
            pickle.dump(self.dataset, f)

        elapsed = time.time() - start_time
        print(f"Dataset generation complete! Total time: {elapsed / 3600:.1f} hours")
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

        # Train surrogate model with tuned hyperparameters
        surrogate = SurrogateEnsemble(
            input_dim=5,
            hidden_sizes=self.hyperparameters['hidden_sizes'],
            ensemble_size=NN_ENSEMBLE_SIZE,
            dropout_rate=self.hyperparameters['dropout']
        )

        surrogate.fit(X_train, y_train, X_val, y_val,
                      epochs=self.hyperparameters['epochs'],
                      batch_size=self.hyperparameters['batch_size'],
                      learning_rate=self.hyperparameters['learning_rate'],
                      verbose=False)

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

        # Plot 1: MAE vs Sample Size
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
        mae_improvements = [mean_mae[i] - mean_mae[i + 1] for i in range(len(mean_mae) - 1)]
        if mae_improvements:
            diminishing_point = sample_sizes[np.argmin(mae_improvements)]
            print(f"• Diminishing returns start around: {diminishing_point} samples")

        # Best overall performance
        best_idx = np.argmax(mean_r2)
        print(
            f"• Best performance: {sample_sizes[best_idx]} samples (R²={mean_r2[best_idx]:.3f}, MAE={mean_mae[best_idx]:.1f})")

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
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        fig.suptitle(f'Ranking Performance Analysis - Study {self.study_id}', fontsize=18)

        # Extract data for plotting
        sizes = [stat['sample_size'] for stat in ranking_stats]
        mean_spearmans = [stat['mean_spearman'] for stat in ranking_stats]
        std_spearmans = [stat['std_spearman'] for stat in ranking_stats]
        min_spearmans = [stat['min_spearman'] for stat in ranking_stats]
        max_spearmans = [stat['max_spearman'] for stat in ranking_stats]

        # Plot: Mean Spearman correlation vs Sample Size
        ax.errorbar(sizes, mean_spearmans, yerr=std_spearmans,
                    marker='o', capsize=5, color='blue')
        ax.set_xlabel('Training Sample Size', fontsize=14)
        ax.set_ylabel('Spearman Rank Correlation', fontsize=14)
        ax.set_title('Mean Ranking Performance vs Sample Size', fontsize=16)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0.7, color='green', linestyle='--', alpha=0.7, label='Good Ranking (ρ=0.7)')
        ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Moderate Ranking (ρ=0.5)')
        ax.legend(fontsize=12)
        ax.set_ylim([-0.3, 1.05])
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


def load_and_analyze_study_with_tuning(study_id):
    """Load dataset, perform hyperparameter tuning, then analyze with tuned parameters"""
    try:
        # First, load the dataset
        dataset_path = f"Studies/{study_id}/data/{shape_name}_full_dataset.pkl"
        if not os.path.exists(dataset_path):
            print(f"Dataset not found at {dataset_path}")
            return

        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
        print(f"Loaded dataset with {len(dataset)} design-fitness pairs")

        # Perform hyperparameter tuning
        tuner = HyperparameterTuner(
            dataset=dataset,
            tuning_sample_size=TUNING_SAMPLE_SIZE,
            n_trials=TUNING_N_TRIALS
        )

        # Run sequential tuning
        best_params = tuner.tune_sequential()

        # Save tuning results
        tuning_results_path = f"Studies/{study_id}/data/hyperparameter_tuning.json"
        tuner.save_tuning_results(tuning_results_path)

        # Now run the analysis with tuned hyperparameters
        print("\n=== RUNNING ANALYSIS WITH TUNED HYPERPARAMETERS ===")

        # Create a new study object with tuned parameters
        study = SampleSizeStudy(study_id, hyperparameters=best_params)
        study.dataset = dataset  # Use the loaded dataset

        # Re-run the sample size evaluation with tuned parameters
        all_results = []

        for sample_size in SAMPLE_SIZES:
            if sample_size > len(dataset) - TEST_SET_SIZE:
                print(f"Skipping sample size {sample_size} (larger than available data)")
                continue

            print(f"\n=== Testing Sample Size {sample_size} (with tuned params) ===")

            for seed in range(N_RANDOM_SEEDS):
                try:
                    result = study.evaluate_sample_size(sample_size, seed)
                    all_results.append(result)
                except Exception as e:
                    print(f"  Error with sample size {sample_size}, seed {seed}: {e}")

        # Store and save results
        study.results = all_results

        # Save results with "_tuned" suffix
        results_path = f"Studies/{study_id}/data/sample_size_results_tuned.pkl"
        with open(results_path, 'wb') as f:
            pickle.dump(all_results, f)

        json_path = f"Studies/{study_id}/data/sample_size_results_tuned.json"
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)

        print(f"\n💾 Tuned results saved to {results_path} and {json_path}")

        # Analyze results
        study.analyze_results()

    except Exception as e:
        print(f"Error in analysis with tuning: {e}")
        import traceback
        traceback.print_exc()

def load_and_analyze_study(study_id):
    """Load and analyze results from a completed study (original function without tuning)"""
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


if __name__ == "__main__":
    # Choose what to run:
    OPTION = 2  # 1: Run new study, 2: Analyze existing study with hyperparameter tuning

    if OPTION == 1:
        study_id = 1  # get_next_study_id()
        print(f"Starting sample size study {study_id}")
        print(f"Will generate {TOTAL_DATASET_SIZE} designs and test sample sizes: {SAMPLE_SIZES}")

        study = SampleSizeStudy(study_id)
        study.run_sample_size_study(study_id)

        print(f"\nStudy {study_id} complete!")

    elif OPTION == 2:
        # NEW: Analyze with hyperparameter tuning
        study_id = get_next_study_id() - 1
        if study_id < 1:
            print("No studies found. Run a study first (Option 1).")
        else:
            print(f"Analyzing study {study_id} with hyperparameter tuning")
            load_and_analyze_study_with_tuning(study_id)

    elif OPTION == 3:
        study_id = get_next_study_id()
        print(f"Starting sample size study {study_id}")
        print(f"Will generate {TOTAL_DATASET_SIZE} designs and test sample sizes: {SAMPLE_SIZES}")

        study = SampleSizeStudy(study_id)

        old_id = 1  # Replace with the ID of an existing study to use its dataset

        study.run_sample_size_study(old_id)

        print(f"\nStudy {study_id} complete!")