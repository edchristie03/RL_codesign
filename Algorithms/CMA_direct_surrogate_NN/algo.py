from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
import random
import numpy as np
import pickle
import json
import os
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist
from scipy import stats
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')

# CMA-ES Co-Design Parameters
INITIAL_SAMPLES = 10  # Initial random samples to bootstrap surrogate
NUM_GENERATIONS = 10
UCB_KAPPA = 3.0

# CMA-ES specific parameters (configurable)
CMAES_POPULATION_SIZE_BASE = 10  # Configurable - default based on 4 + 3*ln(n) for n=5
PARENTS_BASE = None  # Default to population_size // 2 if None
CMAES_POPULATION_SIZE_SURROGATE = 50
PARENTS_SURROGATE = 5  # Default to population_size // 2 if None

CMAES_SIGMA = 70.0  # Initial step size (configurable)
CMAES_BOUNDS_WEIGHT = 1e3  # Weight for bounds penalty (configurable)

# Surrogate filtering thresholds
MAX_POLICIES_PER_GENERATION = 10  # Limit expensive training (configurable)

# Neural Network Parameters (configurable)
NN_HIDDEN_SIZES = [256, 128, 64]
NN_LEARNING_RATE = 1e-3
NN_BATCH_SIZE = 4
NN_EPOCHS = 500
NN_DROPOUT = 0.2
NN_ENSEMBLE_SIZE = 5

class SurrogateNN(nn.Module):
    """Neural network that directly predicts design fitness"""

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

class DirectSurrogateEnsemble:
    """Ensemble that directly predicts fitness from design vectors"""

    def __init__(self, input_dim=5, hidden_sizes=[256, 128, 64], ensemble_size=5, dropout_rate=0.2):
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

    def fit(self, X_train, y_train, X_val, y_val, epochs=500, batch_size=64, learning_rate=1e-3):
        """Train ensemble with validation-based early stopping"""

        X_train_scaled = self.scaler_X.fit_transform(X_train)
        y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

        X_val_scaled = self.scaler_X.transform(X_val)
        y_val_scaled = self.scaler_y.transform(y_val.reshape(-1, 1)).flatten()

        X_train_tensor = torch.FloatTensor(X_train_scaled).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train_scaled).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val_scaled).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val_scaled).to(self.device)

        dataset = TensorDataset(X_train_tensor, y_train_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        for i, model in enumerate(self.models):
            print(f"Training ensemble model {i + 1}/{self.ensemble_size}")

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

                avg_train_loss = total_train_loss / len(dataloader)

                # Validation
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

                if (epoch + 1) % 50 == 0:
                    print(f"  Epoch {epoch + 1}, Train: {avg_train_loss:.6f}, Val: {val_loss:.6f}")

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

class CMAESOptimizer:
    """CMA-ES implementation for design optimization with per-dimension sigma support"""

    def __init__(self, dimension, bounds, population_size=None, sigma=None, symmetry=False, parents=None):
        self.dimension = dimension
        self.bounds = np.array(list(bounds.values()))
        self.lower_bounds = self.bounds[:, 0]
        self.upper_bounds = self.bounds[:, 1]
        self.symmetry = symmetry

        # CMA-ES parameters (configurable)
        self.population_size = population_size or (4 + int(3 * np.log(dimension)))
        self.mu = parents if parents else self.population_size // 2  # Number of parents

        # Handle per-dimension or scalar sigma
        if sigma is None:
            # Default sigma as 1/4 of the range for each dimension
            self.sigma = (self.upper_bounds - self.lower_bounds) / 4
        elif np.isscalar(sigma):
            # Scalar sigma - same for all dimensions
            self.sigma = np.full(dimension, float(sigma), dtype=np.float64)
        else:
            # Per-dimension sigma
            sigma_array = np.array(sigma, dtype=np.float64)
            if sigma_array.shape == (dimension,):
                self.sigma = sigma_array.copy()
            elif len(sigma_array) < dimension:
                # If fewer sigmas provided, extend with the last value or default
                self.sigma = np.full(dimension, float(sigma_array[-1]), dtype=np.float64)
                self.sigma[:len(sigma_array)] = sigma_array
            else:
                # If more sigmas provided, truncate
                self.sigma = sigma_array[:dimension]

        # Initialize mean to center of bounds
        self.mean = (self.lower_bounds + self.upper_bounds) / 2

        # Weights for recombination
        self.weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = self.weights / np.sum(self.weights)
        self.mu_eff = 1.0 / np.sum(self.weights ** 2)

        # Strategy parameters
        self.cc = (4 + self.mu_eff / dimension) / (dimension + 4 + 2 * self.mu_eff / dimension)
        self.cs = (self.mu_eff + 2) / (dimension + self.mu_eff + 5)
        self.c1 = 2 / ((dimension + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(1 - self.c1, 2 * (self.mu_eff - 2 + 1 / self.mu_eff) / ((dimension + 2) ** 2 + self.mu_eff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mu_eff - 1) / (dimension + 1)) - 1) + self.cs

        # Dynamic strategy parameters
        self.pc = np.zeros(dimension)
        self.ps = np.zeros(dimension)
        self.C = np.eye(dimension)
        self.B = np.eye(dimension)
        self.D = np.ones(dimension)
        self.invsqrtC = np.eye(dimension)
        self.eigeneval = 0
        self.chiN = dimension ** 0.5 * (1 - 1.0 / (4 * dimension) + 1.0 / (21 * dimension ** 2))

        self.generation = 0

    def clip_to_bounds(self, x):
        """Clip design vector to bounds"""
        clipped = np.clip(x, self.lower_bounds, self.upper_bounds)

        if self.symmetry:
            # Extract finger lengths
            lf1, rf1, lf2, rf2 = clipped[1], clipped[2], clipped[3], clipped[4]

            # Enforce asymmetry: left_total >= right_total
            left_total = lf1 + lf2
            right_total = rf1 + rf2

            if left_total < right_total:
                print("Applying symmetry constraints")
                # Swap left and right sides entirely
                clipped[1], clipped[2] = clipped[2], clipped[1]  # swap lf1 <-> rf1
                clipped[3], clipped[4] = clipped[4], clipped[3]  # swap lf2 <-> rf2

        return clipped

    def ask(self):
        """Generate new population"""
        # Update B and D from C
        if self.generation - self.eigeneval > self.population_size / (self.c1 + self.cmu) / self.dimension / 10:
            self.eigeneval = self.generation
            self.C = np.triu(self.C) + np.triu(self.C, 1).T  # Ensure symmetry
            D2, self.B = np.linalg.eigh(self.C)
            self.D = np.sqrt(np.maximum(D2, 1e-14))
            self.invsqrtC = self.B @ np.diag(1.0 / self.D) @ self.B.T

        # Generate samples
        samples = []
        for _ in range(self.population_size):
            z = np.random.standard_normal(self.dimension)
            y = self.B @ (self.D * z)
            # Apply per-dimension sigma scaling
            x = self.mean + self.sigma * y
            x = self.clip_to_bounds(x)
            samples.append(x)

        return np.array(samples)

    def tell(self, solutions, fitness_values):
        """Update distribution based on fitness values"""
        # Sort by fitness (higher is better)
        sorted_indices = np.argsort(fitness_values)[::-1]
        sorted_solutions = solutions[sorted_indices]

        # Update mean
        old_mean = self.mean.copy()
        self.mean = np.sum(self.weights[:, np.newaxis] * sorted_solutions[:self.mu], axis=0)
        self.mean = self.clip_to_bounds(self.mean)

        # Update evolution paths (normalize by per-dimension sigma)
        y = (self.mean - old_mean) / self.sigma
        z = self.invsqrtC @ y

        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mu_eff) * z
        hsig = (np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.generation + 1))
                < 1.4 + 2 / (self.dimension + 1))

        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mu_eff) * y

        # Update covariance matrix (normalize by per-dimension sigma)
        artmp = (sorted_solutions[:self.mu] - old_mean) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C +
                  self.c1 * (self.pc[:, np.newaxis] @ self.pc[np.newaxis, :] +
                             (1 - hsig) * self.cc * (2 - self.cc) * self.C) +
                  self.cmu * artmp.T @ np.diag(self.weights) @ artmp)

        # Update step size (use geometric mean of sigma for overall scaling)
        sigma_geometric_mean = np.exp(np.mean(np.log(self.sigma)))
        sigma_scale = np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))

        # Scale all sigma values by the same factor to maintain relative scaling
        self.sigma *= sigma_scale

        self.generation += 1

    def get_mean(self):
        """Get current distribution mean"""
        return self.mean.copy()

    def get_sigma(self):
        """Get current sigma values"""
        return self.sigma.copy()

class CMAESCoDesign:
    """CMA-ES based co-design with surrogate model"""

    def __init__(self, experiment_id, symmetry=False, seed=None):
        self.experiment_id = experiment_id
        self.nn_model = None
        self.trained_designs = {}  # {design: {'fitness': float, 'model_path': str, 'generation': int}}
        self.surrogate_data = []  # [(design, fitness)] - only for designs we actually trained
        self.symmetry = symmetry

        # Initialize CMA-ES
        self.cmaes = CMAESOptimizer(
            dimension=len(BOUNDS),
            bounds=BOUNDS,
            population_size=CMAES_POPULATION_SIZE_SURROGATE,
            sigma=CMAES_SIGMA,
            symmetry=self.symmetry,
            parents=PARENTS_SURROGATE  # Use default mu = population_size // 2
        )

        self.seed = seed
        self.global_best_design = None
        self.global_best_fitness = float('-inf')
        self.global_best_generation = 0

        # Track generation data
        self.generation_data = []  # Store mean, best fitness, etc. for each generation
        self.surrogate_stats = {}

        self.save_experiment_config()

    def save_experiment_config(self):
        """Save experiment configuration parameters to file"""
        config = {
            'experiment_metadata': {
                'experiment_id': self.experiment_id,
                'timestamp': datetime.now().isoformat(),
                'shape_name': shape_name,
                'vertex': vertex
            },
            'co_design_parameters': {
                'INITIAL_SAMPLES': INITIAL_SAMPLES,
                'CMAES_POPULATION_SIZE_SURROGATE': CMAES_POPULATION_SIZE_SURROGATE,
                'CMAES_POPULATION_SIZE_BASE': CMAES_POPULATION_SIZE_BASE,
                'PARENTS_BASE': PARENTS_BASE,
                'PARENTS_SURROGATE': PARENTS_SURROGATE,
                'CMAES_SIGMA': CMAES_SIGMA,
                'NUM_GENERATIONS': NUM_GENERATIONS,
                'UCB_KAPPA': UCB_KAPPA,
                'CMAES_BOUNDS_WEIGHT': CMAES_BOUNDS_WEIGHT
            },
            'surrogate_filtering': {
                'MIN_PREDICTED_FITNESS': MIN_PREDICTED_FITNESS,
                'MAX_POLICIES_PER_GENERATION': MAX_POLICIES_PER_GENERATION
            },
            'neural_network_parameters': {
                'NN_HIDDEN_SIZES': NN_HIDDEN_SIZES,
                'NN_LEARNING_RATE': NN_LEARNING_RATE,
                'NN_BATCH_SIZE': NN_BATCH_SIZE,
                'NN_EPOCHS': NN_EPOCHS,
                'NN_DROPOUT': NN_DROPOUT,
                'NN_ENSEMBLE_SIZE': NN_ENSEMBLE_SIZE
            },
            'design_bounds': BOUNDS,
            'seed': self.seed
        }

        # Create experiment directory if it doesn't exist
        experiment_dir = f"Experiments/{self.experiment_id}"
        os.makedirs(experiment_dir, exist_ok=True)

        # Save as JSON for easy reading
        config_path = f"{experiment_dir}/experiment_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        # Also save as pickle for exact reproduction
        config_pickle_path = f"{experiment_dir}/experiment_config.pkl"
        with open(config_pickle_path, 'wb') as f:
            pickle.dump(config, f)

        print(f"📋 Experiment configuration saved to {config_path}")

    def design_tuple_to_array(self, design_tuple):
        """Convert design tuple to numpy array"""
        return np.array(list(design_tuple))

    def design_array_to_tuple(self, design_array):
        """Convert design array to tuple (rounded for consistency)"""
        return tuple(int(round(x, 0)) for x in design_array)

    def train_and_evaluate_design(self, design_vector, generation, seed=None):
        """Train a policy for a design and evaluate it"""
        print(f"🔧 Training policy for design: {tuple(int(x) for x in design_vector)}")

        N_ENVS = 8
        policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

        def make_env(vertex, rank, design_vector, render=False):
            def _init():
                env_seed = seed + rank if seed else None
                if env_seed:
                    set_all_seeds(env_seed)  # Set seeds in the subprocess

                env = Environment(vertex, training=True, render_mode="human" if render else None,
                                  design_vector=design_vector)
                env = Monitor(env)
                return env

            return _init

        class SaveBestWithStats(EvalCallback):
            def __init__(self, *args, vecnormalize, experiment_id, design_id, generation, **kwargs):
                super().__init__(*args, **kwargs)
                self.vecnormalize = vecnormalize
                self.experiment_id = experiment_id
                self.design_id = design_id
                self.generation = generation

            def _on_step(self) -> bool:
                old_reward = self.best_mean_reward
                continue_training = super()._on_step()

                if self.best_mean_reward > old_reward:
                    stats_dir = f"Experiments/{self.experiment_id}/normalise_stats"
                    os.makedirs(stats_dir, exist_ok=True)
                    self.vecnormalize.save(f"{stats_dir}/design_{self.design_id}_gen{self.generation}.pkl")

                return continue_training

        # Create unique ID for this design
        design_id = len(self.trained_designs)

        # Training envs
        train_env = SubprocVecEnv([make_env(vertex, i, design_vector) for i in range(N_ENVS)], start_method="spawn")
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False)

        # Evaluation env
        eval_env_fast = DummyVecEnv([make_env(vertex, 0, design_vector, render=False)])
        eval_env_fast = VecNormalize(eval_env_fast, norm_obs=True, norm_reward=False, training=False)
        eval_env_fast.obs_rms = train_env.obs_rms

        models_dir = f"Experiments/{self.experiment_id}/models/design_{design_id}_gen{generation}"
        os.makedirs(models_dir, exist_ok=True)

        # Stop training if no model improvement after 1 evaluations
        stop_callback = StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=19,
            min_evals=10,
            verbose=1)

        best_ckpt = SaveBestWithStats(
            eval_env_fast,
            vecnormalize=train_env,
            experiment_id=self.experiment_id,
            design_id=design_id,
            generation=generation,
            best_model_save_path=models_dir,
            n_eval_episodes=10,
            eval_freq=EVAL_FREQ,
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
            tensorboard_log=f"Experiments/{self.experiment_id}/ppo_gripper_tensorboard/",
            policy_kwargs=policy_kwargs,
            ent_coef=0.05,
            learning_rate=1e-3,
        )

        model.learn(total_timesteps=TOTAL_STEPS, callback=[best_ckpt])

        train_env.close()
        eval_env_fast.close()

        # Load best model and do final evaluation
        best_model = PPO.load(f"{models_dir}/best_model")

        # Final evaluation
        test_env = DummyVecEnv(
            [lambda: Environment(vertex, training=False, render_mode=None, design_vector=design_vector)])

        stats_path = f"Experiments/{self.experiment_id}/normalise_stats/design_{design_id}_gen{generation}.pkl"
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

        # Store results
        self.trained_designs[design_vector] = {
            'fitness': fitness,
            'model_path': f"{models_dir}/best_model",
            'stats_path': stats_path,
            'generation': generation,
            'design_id': design_id
        }

        # Add to surrogate dataset
        self.surrogate_data.append((design_vector, fitness))

        return fitness

    def fit_surrogate(self):
        """Train surrogate model on designs we've actually trained"""
        print("=== Fitting Surrogate Model ===")

        if len(self.surrogate_data) < 5:
            print("Not enough data for surrogate training!")
            return

        # Prepare data
        X = np.array([list(design) for design, _ in self.surrogate_data])
        y = np.array([fitness for _, fitness in self.surrogate_data])

        # Remove invalid data
        valid_mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X = X[valid_mask]
        y = y[valid_mask]

        print(f"Training surrogate on {len(X)} designs")

        # Train/validation split
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        val_size = max(1, int(len(X) * 0.2))
        train_size = len(X) - val_size

        X_train, X_val = X[indices[:train_size]], X[indices[train_size:]]
        y_train, y_val = y[indices[:train_size]], y[indices[train_size:]]

        # Train surrogate
        self.nn_model = DirectSurrogateEnsemble(
            input_dim=len(BOUNDS),
            hidden_sizes=NN_HIDDEN_SIZES,
            ensemble_size=NN_ENSEMBLE_SIZE,
            dropout_rate=NN_DROPOUT
        )

        self.nn_model.fit(X_train, y_train, X_val, y_val,
                          epochs=NN_EPOCHS, batch_size=NN_BATCH_SIZE, learning_rate=NN_LEARNING_RATE)

        # Validation
        if len(X_val) > 0:
            y_pred_val, y_std_val = self.nn_model.predict(X_val)
            mse_val = np.mean((y_pred_val - y_val) ** 2)
            mae_val = np.mean(np.abs(y_pred_val - y_val))
            print(f"Surrogate validation - MSE: {mse_val:.2f}, MAE: {mae_val:.2f}")

    def hybrid_evaluation(self, candidates, generation):
        """Hybrid approach: train best candidates, use surrogate for others"""
        print("=== Hybrid Surrogate Evaluation ===")

        # Convert to arrays for surrogate prediction
        candidate_arrays = np.array([list(design) for design in candidates])

        # Get surrogate predictions for all candidates
        predictions, uncertainties = self.nn_model.predict(candidate_arrays)
        ucb_scores = predictions + UCB_KAPPA * uncertainties

        # Rank by UCB score (best first)
        ranked_indices = np.argsort(ucb_scores)[::-1]

        print(f"Top {min(10, len(candidates))} candidates by UCB:")
        for i, idx in enumerate(ranked_indices[:10]):
            design = candidates[idx]
            pred = predictions[idx]
            unc = uncertainties[idx]
            ucb = ucb_scores[idx]
            print(f"  {i + 1}. UCB={ucb:.1f} (μ={pred:.1f}, σ={unc:.1f}) {design}")

        # Evaluate candidates - train top ones that meet threshold
        fitness_values = [0.0] * len(candidates)  # Initialize fitness array
        prediction_data = []
        trained_count = 0

        # Go through candidates in UCB rank order
        for rank, idx in enumerate(ranked_indices):
            candidate = candidates[idx]
            pred = predictions[idx]
            unc = uncertainties[idx]
            ucb = ucb_scores[idx]

            # Train if: within budget, above threshold, and not already trained
            should_train = (trained_count < MAX_POLICIES_PER_GENERATION and pred >= MIN_PREDICTED_FITNESS)

            if should_train:
                # Train this candidate
                if candidate not in self.trained_designs:
                    fitness = self.train_and_evaluate_design(candidate, generation)
                else:
                    fitness = self.trained_designs[candidate]['fitness']

                fitness_values[idx] = fitness
                prediction_data.append((candidate, pred, unc, ucb))
                trained_count += 1

            else:
                # Set fitness to -inf to avoid selection
                fitness_values[idx] = float('-inf')
                if trained_count >= MAX_POLICIES_PER_GENERATION:
                    reason = "budget exhausted"
                else:
                    reason = f"below threshold ({pred:.1f} < {MIN_PREDICTED_FITNESS})"

                print(f"Skipping training for candidate {tuple(int(x) for x in candidate)} ({reason})")


        print(f"Trained {len(prediction_data)} candidates")
        return np.array(fitness_values), prediction_data

    def track_prediction_accuracy(self, generation, predictions_data, actual_results):
        """Track how well the surrogate predicted fitness for trained designs"""
        if generation not in self.surrogate_stats:
            self.surrogate_stats[generation] = {
                'designs': [],
                'predictions': [],
                'actual_values': [],
                'errors': [],
                'uncertainties': [],
                'ucb_scores': []
            }

        gen_stats = self.surrogate_stats[generation]

        for (design, predicted, uncertainty, ucb), actual_fitness in zip(predictions_data, actual_results):

            error = abs(actual_fitness - predicted)

            gen_stats['designs'].append(design)
            gen_stats['predictions'].append(predicted)
            gen_stats['actual_values'].append(actual_fitness)
            gen_stats['errors'].append(error)
            gen_stats['uncertainties'].append(uncertainty)
            gen_stats['ucb_scores'].append(ucb)

            print(f"📊 Prediction vs Actual for {tuple(int(x) for x in design)}:")
            print(f"   Predicted: {predicted:.1f} ± {uncertainty:.1f}")
            print(f"   Actual: {actual_fitness:.1f}")
            print(f"   Error: {error:.1f}")

    def save_generation_data(self, generation, mean_design, population_fitness, trained_indices=None):
        """Save generation data including mean design"""
        os.makedirs(f"Experiments/{self.experiment_id}/evolution_data", exist_ok=True)

        # Update global best
        best_idx = np.argmax(population_fitness)
        best_fitness = population_fitness[best_idx]

        if best_fitness > self.global_best_fitness:
            self.global_best_fitness = best_fitness
            self.global_best_generation = generation
            print(f"🌟 New global best: {self.global_best_fitness:.2f} at generation {generation}")

        data = {
            'generation': generation,
            'mean_design': mean_design,
            'population_fitness': population_fitness,
            'best_fitness': best_fitness,
            'mean_fitness': np.mean(population_fitness),
            'std_fitness': np.std(population_fitness),
            'global_best_fitness': self.global_best_fitness,
            'global_best_generation': self.global_best_generation,
            'total_designs_trained': len(self.trained_designs),
            'surrogate_data_size': len(self.surrogate_data),
            'cmaes_sigma': self.cmaes.sigma,
            'trained_indices': trained_indices,
            'timestamp': datetime.now().isoformat()
        }

        self.generation_data.append(data)

        with open(f"Experiments/{self.experiment_id}/evolution_data/generation_{generation}.pkl", 'wb') as f:
            pickle.dump(data, f)

    def save_surrogate_stats(self):
        """Save surrogate prediction statistics"""
        if not self.surrogate_stats:
            return

        # Convert to JSON-serializable format
        stats_to_save = {}
        for generation, gen_data in self.surrogate_stats.items():
            stats_to_save[str(generation)] = {
                key: [float(x) if isinstance(x, (np.integer, np.floating)) else x for x in values]
                for key, values in gen_data.items()
            }

        os.makedirs(f"Experiments/{self.experiment_id}/Surrogate_Data", exist_ok=True)
        filepath = f"Experiments/{self.experiment_id}/Surrogate_Data/surrogate_predictions.json"

        with open(filepath, 'w') as f:
            json.dump(stats_to_save, f, indent=2)

    def run_optimization(self, base_seed=None):
        """Run CMA-ES co-design optimization"""
        print("=== CMA-ES CO-DESIGN OPTIMIZATION ===")
        print(f"Population size: {CMAES_POPULATION_SIZE_SURROGATE}")
        print(f"Initial sigma: {CMAES_SIGMA}")
        print(f"Max policies per generation: {MAX_POLICIES_PER_GENERATION}")

        # Initial sampling - train a few random designs to bootstrap surrogate
        print(f"=== Initial Sampling ({INITIAL_SAMPLES} designs) ===")

        # Generate initial random designs
        initial_designs = []
        for i in range(INITIAL_SAMPLES):
            design_array = np.random.uniform(self.cmaes.lower_bounds, self.cmaes.upper_bounds)
            design_tuple = self.design_array_to_tuple(design_array)
            initial_designs.append(design_tuple)

        trained_indices = []
        # Train initial designs
        for i, design in enumerate(initial_designs):
            print(f"Training initial design {i + 1}/{len(initial_designs)}")
            self.train_and_evaluate_design(design, generation=0, seed=base_seed)
            trained_indices.append(i)

        # Fit initial surrogate
        self.fit_surrogate()

        # Save initial generation data
        initial_population_fitness = [fitness for _, fitness in self.surrogate_data]
        self.save_generation_data(0, self.cmaes.get_mean(), initial_population_fitness, trained_indices)

        # Main CMA-ES optimization loop
        for generation in range(1, NUM_GENERATIONS + 1):
            print(f"\n{'=' * 60}")
            print(f"GENERATION {generation}/{NUM_GENERATIONS}")
            print('=' * 60)
            print(f"CMA-ES mean: {tuple(int(x) for x in self.cmaes.get_mean())}")
            print(f"CMA-ES sigma: {[round(x) for x in self.cmaes.sigma]}")

            # Generate candidates from CMA-ES
            candidate_arrays = self.cmaes.ask()
            mean_design = self.cmaes.get_mean()
            candidate_arrays[0] = mean_design
            candidates = [self.design_array_to_tuple(arr) for arr in candidate_arrays]

            print(f"Generated {len(candidates)} CMA-ES candidates")

            # Hybrid evaluation: train best, predict others
            fitness_values, prediction_data = self.hybrid_evaluation(candidates, generation)

            # Track prediction accuracy for trained designs
            if prediction_data:
                # Only track accuracy for designs that were actually trained
                trained_predictions = []
                trained_actuals = []
                for (design, pred, unc, ucb) in prediction_data:
                    if design in self.trained_designs:
                        trained_predictions.append((design, pred, unc, ucb))
                        trained_actuals.append(self.trained_designs[design]['fitness'])

                if trained_predictions:
                    self.track_prediction_accuracy(generation, trained_predictions, trained_actuals)

            # Update CMA-ES with fitness values
            self.cmaes.tell(candidate_arrays, fitness_values)

            # Refit surrogate with new training data
            if len(self.surrogate_data) >= 5:
                self.fit_surrogate()

            # Save generation data
            mean_design = self.cmaes.get_mean()
            trained_indices = [i for i, (design, _, _, _) in enumerate(prediction_data) if design in self.trained_designs] if prediction_data else []

            self.save_generation_data(generation, mean_design, fitness_values, trained_indices)

            # Print generation statistics
            print(f"\nGeneration {generation} Statistics:")
            print(f"  Mean design: {tuple(int(x) for x in mean_design)}")
            print(f"  Best fitness: {np.max(fitness_values):.2f}")
            print(f"  Mean fitness: {np.mean(fitness_values):.2f}")
            print(f"  Std fitness: {np.std(fitness_values):.2f}")
            print(f"  Total designs trained: {len(self.trained_designs)}")
            print(f"  Surrogate dataset size: {len(self.surrogate_data)}")
            print(f"  CMA-ES sigma: {[round(x) for x in self.cmaes.sigma]}")

        # Final results
        print(f"\n{'=' * 60}")
        print("OPTIMIZATION COMPLETE")
        print('=' * 60)

        # Find best design from all trained designs
        if self.trained_designs:
            best_design = max(self.trained_designs.items(), key=lambda x: x[1]['fitness'])
            self.global_best_design = best_design[0]
            self.global_best_fitness = best_design[1]['fitness']

        print(f"Best design: {tuple(int(x) for x in self.global_best_design)}")
        print(f"Best fitness: {self.global_best_fitness:.2f}")
        print(f"Total designs trained: {len(self.trained_designs)}")

        # Save final results
        final_results = {
            'best_design': self.global_best_design,
            'best_fitness': self.global_best_fitness,
            'best_generation': self.global_best_generation,
            'trained_designs': self.trained_designs,
            'total_designs_trained': len(self.trained_designs),
            'final_mean_design': self.cmaes.get_mean(),
            'final_sigma': self.cmaes.sigma,
            'generation_data': self.generation_data,
            'parameters': {
                'initial_samples': INITIAL_SAMPLES,
                'cmaes_population_size': CMAES_POPULATION_SIZE_SURROGATE,
                'cmaes_sigma': CMAES_SIGMA,
                'num_generations': NUM_GENERATIONS,
                'min_predicted_fitness': MIN_PREDICTED_FITNESS,
                'max_policies_per_generation': MAX_POLICIES_PER_GENERATION,
                'ucb_kappa': UCB_KAPPA
            }
        }

        os.makedirs(f"Experiments/{self.experiment_id}/evolution_data", exist_ok=True)
        with open(f"Experiments/{self.experiment_id}/evolution_data/final_results.pkl", 'wb') as f:
            pickle.dump(final_results, f)

        # Save surrogate prediction statistics
        self.save_surrogate_stats()

        return self.global_best_design, self.global_best_fitness

class BaselineCMAESCoDesign(CMAESCoDesign):
    """Baseline version without surrogate filtering"""

    def __init__(self, experiment_id, symmetry=False, seed=None):
        super().__init__(experiment_id, symmetry=symmetry, seed=seed)
        self.method_name = "baseline"
        self.symmetry = symmetry

        # Initialize CMA-ES
        self.cmaes = CMAESOptimizer(
            dimension=len(BOUNDS),
            bounds=BOUNDS,
            population_size=CMAES_POPULATION_SIZE_BASE,
            sigma=CMAES_SIGMA,
            symmetry=self.symmetry,
            parents=PARENTS_BASE
        )

    def evaluation(self, candidates, generation):
        """No surrogate - just random selection"""
        print("=== Baseline: Train all candidates (No Surrogate) ===")

        print("Candidates for training:")
        # Print selected candidates
        for i, design in enumerate(candidates):
            print(f"  {i + 1}. {design}")

        # Train selected designs and evaluate all with predictions
        fitness_values = [0.0] * len(candidates)

        for i, candidate in enumerate(candidates):
            if candidate not in self.trained_designs:
                fitness = self.train_and_evaluate_design(candidate, generation)
            else:
                fitness = self.trained_designs[candidate]['fitness']
            fitness_values[i] = fitness

        return np.array(fitness_values), []  # No prediction data

    def fit_surrogate(self):
        """Override - don't train surrogate for baseline"""
        print("=== Baseline: Skipping Surrogate Training ===")
        return

    def run_optimization(self, base_seed=None):
        """Run CMA-ES co-design optimization"""
        print("=== CMA-ES CO-DESIGN OPTIMIZATION ===")
        print(f"Population size: {CMAES_POPULATION_SIZE_BASE}")
        print(f"Initial sigma: {CMAES_SIGMA}")
        print(f"Max policies per generation: {MAX_POLICIES_PER_GENERATION}")

        # Main CMA-ES optimization loop
        for generation in range(1, NUM_GENERATIONS + 1):
            print(f"\n{'=' * 60}")
            print(f"GENERATION {generation}/{NUM_GENERATIONS}")
            print('=' * 60)
            print(f"CMA-ES mean: {tuple(int(x) for x in self.cmaes.get_mean())}")
            print(f"CMA-ES sigma: {[round(x) for x in self.cmaes.sigma]}")

            # Generate candidates from CMA-ES
            candidate_arrays = self.cmaes.ask()
            mean_design = self.cmaes.get_mean()
            candidate_arrays[0] = mean_design
            candidates = [self.design_array_to_tuple(arr) for arr in candidate_arrays]

            print(f"Generated {len(candidates)} CMA-ES candidates")

            # Hybrid evaluation: train best, predict others
            fitness_values, prediction_data = self.evaluation(candidates, generation)

            # Update CMA-ES with fitness values
            self.cmaes.tell(candidate_arrays, fitness_values)

            # Save generation data
            mean_design = self.cmaes.get_mean()
            trained_indices = [i for i, (design, _, _, _) in enumerate(prediction_data)
                               if design in self.trained_designs] if prediction_data else []

            self.save_generation_data(generation, mean_design, fitness_values, trained_indices)

            # Print generation statistics
            print(f"\nGeneration {generation} Statistics:")
            print(f"  Mean design: {tuple(int(x) for x in mean_design)}")
            print(f"  Best fitness: {np.max(fitness_values):.2f}")
            print(f"  Mean fitness: {np.mean(fitness_values):.2f}")
            print(f"  Std fitness: {np.std(fitness_values):.2f}")
            print(f"  Total designs trained: {len(self.trained_designs)}")
            print(f"  Surrogate dataset size: {len(self.surrogate_data)}")
            print(f"  CMA-ES sigma: {[round(x) for x in self.cmaes.sigma]}")

        # Final results
        print(f"\n{'=' * 60}")
        print("OPTIMIZATION COMPLETE")
        print('=' * 60)

        # Find best design from all trained designs
        if self.trained_designs:
            best_design = max(self.trained_designs.items(), key=lambda x: x[1]['fitness'])
            self.global_best_design = best_design[0]
            self.global_best_fitness = best_design[1]['fitness']

        print(f"Best design: {tuple(int(x) for x in self.global_best_design)}")
        print(f"Best fitness: {self.global_best_fitness:.2f}")
        print(f"Total designs trained: {len(self.trained_designs)}")

        # Save final results
        final_results = {
            'best_design': self.global_best_design,
            'best_fitness': self.global_best_fitness,
            'best_generation': self.global_best_generation,
            'trained_designs': self.trained_designs,
            'total_designs_trained': len(self.trained_designs),
            'final_mean_design': self.cmaes.get_mean(),
            'final_sigma': self.cmaes.sigma,
            'generation_data': self.generation_data,
            'parameters': {
                'initial_samples': INITIAL_SAMPLES,
                'cmaes_population_size': CMAES_POPULATION_SIZE_BASE,
                'cmaes_sigma': CMAES_SIGMA,
                'num_generations': NUM_GENERATIONS,
                'min_predicted_fitness': MIN_PREDICTED_FITNESS,
                'max_policies_per_generation': MAX_POLICIES_PER_GENERATION,
                'ucb_kappa': UCB_KAPPA
            }
        }

        os.makedirs(f"Experiments/{self.experiment_id}/evolution_data", exist_ok=True)
        with open(f"Experiments/{self.experiment_id}/evolution_data/final_results.pkl", 'wb') as f:
            pickle.dump(final_results, f)

        # Save surrogate prediction statistics
        self.save_surrogate_stats()

        return self.global_best_design, self.global_best_fitness








### ANALYSIS FUNCTIONS ###

def test_best_design(experiment_id):
    """Test the best design from optimization"""
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
            results = pickle.load(f)

        best_design = results['best_design']
        design_info = results['trained_designs'][best_design]

        print(f"Testing best design: {tuple(int(x) for x in best_design)}")
        print(f"Expected fitness: {design_info['fitness']:.2f}")

        # Load model
        model = PPO.load(design_info['model_path'])

        # Create test environment
        test_env = DummyVecEnv(
            [lambda: Environment(vertex, training=False, render_mode="human", design_vector=best_design)])

        if os.path.exists(design_info['stats_path']):
            test_env = VecNormalize.load(design_info['stats_path'], test_env)
        else:
            test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

        test_env.training = False

        # Run test episodes
        for ep in range(1):
            obs = test_env.reset()
            done = False
            total_reward = 0.0
            print(f"Starting test episode {ep + 1}")

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = test_env.step(action)
                total_reward += reward
                test_env.render()

            print(f"Episode {ep + 1} finished with reward {total_reward}")

        test_env.close()

    except FileNotFoundError as e:
        print("No results found. Run optimization first.")
        print(e)

def analyze_results_trained(experiment_id):
    """Analyze CMA-ES optimization results"""
    try:
        # with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
        #     results = pickle.load(f)
        #
        # print("\n=== CMA-ES Co-Design Results ===")
        # print(f"Best design: {tuple(int(x) for x in results['best_design'])}")
        # print(f"Best fitness: {results['best_fitness']:.2f}")
        # print(f"Found in generation: {results['best_generation']}")
        # print(f"Total designs trained: {results['total_designs_trained']}")
        # print(f"Final mean design: {tuple(int(x) for x in results.get('final_mean_design', 'N/A'))}")
        # print(f"Final sigma: {results.get('final_sigma', 'N/A')}")
        #
        # # Print all trained designs
        # print(f"\nAll Trained Designs:")
        # trained_designs = [(design, info['fitness'], info['generation']) for design, info in
        #                    results['trained_designs'].items()]
        # trained_designs.sort(key=lambda x: x[11], reverse=True)
        #
        # for i, (design, fitness, gen) in enumerate(trained_designs):
        #     print(f"  {i + 11}. {tuple(int(x) for x in design)} | Fitness: {fitness:.2f} | Gen: {gen}")

        # Load generation progression
        generation_files = [f for f in os.listdir(f"Experiments/{experiment_id}/evolution_data")
                            if f.startswith("generation_") and f.endswith(".pkl")]
        generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

        if generation_files:
            print(f"\nCMA-ES Optimization Progression:")
            print("Gen | Mean Design | Best Fit | Mean Fit | Std Fit | Sigma | Trained | Total Trained")
            print("-" * 95)

            # Data for plotting
            generations = []
            mean_fitnesses = []
            std_fitnesses = []
            best_fitnesses = []
            designs_trained_cum = []

            for gen_file in generation_files:
                with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                    gen_data = pickle.load(f)

                gen_num = gen_data['generation']
                generations.append(gen_num)

                mean_design = gen_data.get('mean_design', [0] * len(BOUNDS))
                best_fitness = gen_data.get('best_fitness', 0)
                mean_fitness = gen_data.get('mean_fitness', 0)
                std_fitness = gen_data.get('std_fitness', 0)
                sigma = gen_data.get('cmaes_sigma', 0)
                total_trained = gen_data.get('total_designs_trained', 0)
                trained_this_gen = len(gen_data.get('trained_indices', []))

                # Store for plotting
                mean_fitnesses.append(mean_fitness)
                std_fitnesses.append(std_fitness)
                best_fitnesses.append(best_fitness)
                designs_trained_cum.append(total_trained)

                # Format mean design for display
                mean_design_str = f"[{', '.join(f'{x:.0f}' for x in mean_design)}]"

                print(f"{gen_num:3d} | {mean_design_str:11s} | {best_fitness:8.1f} | {mean_fitness:8.1f} | "
                      f"{std_fitness:7.1f} | {sigma} | {trained_this_gen:7d} | {total_trained:13d}")

            # Create the plot
            if generations:
                fig, ax1 = plt.subplots(figsize=(12, 8))

                # First y-axis (left) - Fitness
                ax1.errorbar(generations, mean_fitnesses, yerr=std_fitnesses,
                             label='Average Fitness ± Std Dev', marker='o', capsize=5, color='blue')

                ax1.plot(generations, best_fitnesses, 'r-', marker='s',
                         label='Best Fitness', linewidth=2)

                ax1.set_xlabel('Generation', fontsize=20)
                ax1.set_ylabel('Fitness', fontsize=20, color='black')
                ax1.tick_params(axis='y', labelcolor='black', labelsize=20)
                ax1.tick_params(axis='x', labelsize=20)
                # ax1.set_ylim(100000, 500000)  # Set scale to 0-100
                ax1.grid(True, alpha=0.3)

                # Second y-axis (right) - Cumulative Designs Trained
                ax2 = ax1.twinx()
                ax2.plot(generations, designs_trained_cum, 'g--', marker='^',
                         label='Cumulative Designs Trained', linewidth=2, color='green')

                ax2.set_ylabel('Cumulative Designs Trained', fontsize=20, color='green')
                ax2.tick_params(axis='y', labelcolor='green', labelsize=20)
                ax2.set_ylim(0, 100)  # Set scale to 0-100

                # Combine legends from both axes
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=20, loc='lower right')

                plt.title(f'Population Fitness Evolution over Co-design Generations', fontsize=20, fontweight='bold')
                plt.tight_layout()

                # Save plot
                plot_path = f"Experiments/{experiment_id}/fitness_evolution_trained.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"\nFitness evolution plot saved to: {plot_path}")

                plt.show()

            plot_design_evolution(experiment_id=experiment_id, steps_before_screenshot=1500,
                                  save_individual_frames=False)

    except FileNotFoundError:
        print("No results found. Run optimization first.")

def analyze_results(experiment_id):
    """Analyze CMA-ES optimization results"""
    try:
        # with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
        #     results = pickle.load(f)
        # #
        # # print("\n=== CMA-ES Co-Design Results ===")
        # # print(f"Best design: {tuple(int(x) for x in results['best_design'])}")
        # # print(f"Best fitness: {results['best_fitness']:.2f}")
        # # print(f"Found in generation: {results['best_generation']}")
        # # print(f"Total designs trained: {results['total_designs_trained']}")
        # # print(f"Final mean design: {tuple(int(x) for x in results.get('final_mean_design', 'N/A'))}")
        # # print(f"Final sigma: {results.get('final_sigma', 'N/A')}")
        # #
        # # Print all trained designs
        # print(f"\nAll Trained Designs:")
        # trained_designs = [(design, info['fitness'], info['generation']) for design, info in
        #                    results['trained_designs'].items()]
        #
        # trained_designs.sort(key=lambda x: x[1], reverse=True)
        #
        # for i, (design, fitness, gen) in enumerate(trained_designs):
        #     print(f"  {i + 11}. {tuple(int(x) for x in design)} | Fitness: {fitness:.2f} | Gen: {gen}")

        # Load generation progression
        generation_files = [f for f in os.listdir(f"Experiments/{experiment_id}/evolution_data")
                            if f.startswith("generation_") and f.endswith(".pkl")]
        generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

        if generation_files:
            print(f"\nCMA-ES Optimization Progression:")
            print("Gen | Mean Design | Best Fit | Mean Fit | Std Fit | Sigma | Trained | Total Trained")
            print("-" * 95)

            # Data for plotting
            generations = []
            mean_fitnesses = []
            std_fitnesses = []
            best_fitnesses = []
            designs_trained_cum = []

            fitnesses = []

            for gen_file in generation_files:
                with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                    gen_data = pickle.load(f)

                gen_num = gen_data['generation']
                generations.append(gen_num)

                mean_design = gen_data.get('mean_design', [0] * len(BOUNDS))

                sigma = gen_data.get('cmaes_sigma', 0)
                total_trained = gen_data.get('total_designs_trained', 0)
                trained_this_gen = len(gen_data.get('trained_indices', []))

                gen_fitness_vals = list(gen_data.get('population_fitness', 0))
                fitnesses.extend(gen_fitness_vals)

                # Sorting fitnesses for best fitness calculation
                fitnesses.sort(reverse=True)

                population = fitnesses[:10]  # Top 10 fitnesses

                best_fitness = population[0]
                mean_fitness = np.mean(population)
                std_fitness = np.std(population)

                # Store for plotting
                mean_fitnesses.append(mean_fitness)
                std_fitnesses.append(std_fitness)
                best_fitnesses.append(best_fitness)
                designs_trained_cum.append(total_trained)

                # Format mean design for display
                mean_design_str = f"[{', '.join(f'{x:.0f}' for x in mean_design)}]"

                print(f"{gen_num:3d} | {mean_design_str:11s} | {best_fitness:8.1f} | {mean_fitness:8.1f} | "
                      f"{std_fitness:7.1f} | {sigma} | {trained_this_gen:7d} | {total_trained:13d}")

            # Create the plot
            if generations:
                fig, ax1 = plt.subplots(figsize=(7.5, 5))

                # First y-axis (left) - Fitness
                ax1.errorbar(generations, mean_fitnesses, yerr=std_fitnesses,
                             label='Average Fitness ± Std Dev', marker='o', capsize=5, color='blue')

                ax1.plot(generations, best_fitnesses, 'r-', marker='s',
                         label='Best Fitness', linewidth=2)

                ax1.set_xlabel('Generation', fontsize=14)
                ax1.set_ylabel('Fitness', fontsize=14, color='black')
                ax1.tick_params(axis='y', labelcolor='black', labelsize=12)
                ax1.tick_params(axis='x', labelsize=12)
                ax1.set_ylim(100000, 500000)  # Set scale to 0-100
                ax1.grid(True, alpha=0.3)

                # Second y-axis (right) - Cumulative Designs Trained
                ax2 = ax1.twinx()
                ax2.plot(generations, designs_trained_cum, 'g--', marker='^',
                         label='Cumulative Designs Trained', linewidth=2, color='green')

                ax2.set_ylabel('Cumulative Designs Trained', fontsize=14, color='green')
                ax2.tick_params(axis='y', labelcolor='green', labelsize=12)
                ax2.set_ylim(0, 100)  # Set scale to 0-100

                # Combine legends from both axes
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc='lower right')

                plt.title(f'Population Fitness Evolution \n over Co-design Generations', fontsize=14, fontweight='bold')
                plt.tight_layout()

                # Save plot
                plot_path = f"Experiments/{experiment_id}/fitness_evolution.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"\nFitness evolution plot saved to: {plot_path}")

                plt.show()

            plot_design_evolution(experiment_id=experiment_id, steps_before_screenshot=200,
                                  save_individual_frames=False)

    except FileNotFoundError:
        print("No results found. Run optimization first.")

def plot_design_evolution(experiment_id, steps_before_screenshot=500, save_individual_frames=True):
    """
    Visualize gripper design evolution by rendering the mean design from each generation
    using the trained policy closest to that mean design.

    Args:
        experiment_id: Experiment ID to analyze
        steps_before_screenshot: Number of environment steps before taking screenshot
        save_individual_frames: Whether to save individual frame images
    """
    import matplotlib.image as mpimg
    from PIL import Image
    import numpy as np
    import os
    import pickle

    print(f"Creating design evolution visualization for experiment {experiment_id}")

    # Load final results to get trained designs
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
            final_results = pickle.load(f)
        trained_designs = final_results['trained_designs']
    except FileNotFoundError:
        print(f"❌ No final results found for experiment {experiment_id}")
        print("Make sure you've run an optimization first.")
        return

    # Load generation data
    evolution_dir = f"Experiments/{experiment_id}/evolution_data"

    generation_files = [f for f in os.listdir(evolution_dir)
                        if f.startswith("generation_") and f.endswith(".pkl")]
    generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    # Create output directory
    output_dir = f"Experiments/{experiment_id}/design_evolution"
    os.makedirs(output_dir, exist_ok=True)

    # Collect mean designs from each generation and find closest trained design
    design_info = []
    generation_numbers = []

    def find_closest_trained_design(mean_design, trained_designs):
        """Find the closest trained design to the mean design"""
        mean_array = np.array(mean_design)
        min_distance = float('inf')
        closest_design = None

        for trained_design in trained_designs.keys():
            trained_array = np.array(trained_design)
            distance = np.linalg.norm(mean_array - trained_array)
            if distance < min_distance:
                min_distance = distance
                closest_design = trained_design

        return closest_design, min_distance

    for gen_file in generation_files:
        with open(f"{evolution_dir}/{gen_file}", 'rb') as f:
            gen_data = pickle.load(f)

        gen_num = gen_data['generation']
        mean_design = gen_data.get('mean_design')

        if mean_design is not None:
            generation_numbers.append(gen_num)

            # Find the closest trained design to this mean
            closest_design, distance = find_closest_trained_design(mean_design, trained_designs)

            if closest_design is not None:
                design_info.append({
                    'generation': gen_num,
                    'mean_design': tuple(int(x) for x in mean_design),
                    'closest_trained_design': closest_design,
                    'distance_to_closest': distance,
                    'model_path': trained_designs[closest_design]['model_path'],
                    'stats_path': trained_designs[closest_design]['stats_path']
                })
                print(f"Gen {gen_num}: Mean design {tuple(int(x) for x in mean_design)} -> "
                      f"Using trained design {closest_design} (distance: {distance:.2f})")
            else:
                print(f"Gen {gen_num}: No trained design found for mean {tuple(int(x) for x in mean_design)}")

    print(f"Found {len(design_info)} generations to visualize")

    if not design_info:
        print("❌ No valid generation data found!")
        return

    # Print design evolution summary
    print("\nDesign Evolution Summary:")
    print("Gen | Mean Design        | Closest Trained    | Distance | Model Available")
    print("-" * 80)
    for info in design_info:
        mean_str = str(info['mean_design'])
        closest_str = str(info['closest_trained_design'])
        distance = info['distance_to_closest']
        model_exists = os.path.exists(info['model_path'] + '.zip')
        print(
            f"{info['generation']:3d} | {mean_str:18s} | {closest_str:18s} | {distance:8.2f} | {'✓' if model_exists else '✗'}")

    # Create environments and capture screenshots using trained policies
    screenshot_paths = []

    for i, info in enumerate(design_info):

        gen_num = info['generation']
        mean_design = info['mean_design']
        closest_design = info['closest_trained_design']
        model_path = info['model_path']
        stats_path = info['stats_path']

        print(f"\nProcessing Generation {gen_num}...")
        print(f"  Mean design: {mean_design}")
        print(f"  Using trained design: {closest_design}")

        try:
            # Check if model file exists
            if not os.path.exists(model_path + '.zip'):
                print(f"  ❌ Model file not found: {model_path}.zip")
                continue

            # Load the trained model
            print(f"  📂 Loading model from: {model_path}")
            model = PPO.load(model_path)

            # Create environment with the mean design (not the closest trained design)
            # We use the mean design for visualization but the trained policy from closest design
            test_env = DummyVecEnv(
                [lambda: Environment(vertex, training=False, render_mode="rgb_array", design_vector=mean_design)])

            # Load normalization stats if available
            if os.path.exists(stats_path):
                print(f"  📊 Loading stats from: {stats_path}")
                test_env = VecNormalize.load(stats_path, test_env)
            else:
                print(f"  ⚠️  Stats file not found, using default normalization: {stats_path}")
                test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

            test_env.training = False

            # Reset environment
            obs = test_env.reset()

            # Take steps using the trained policy
            for step in range(steps_before_screenshot):
                # Use trained policy instead of random actions
                action, _ = model.predict(obs, deterministic=True)

                # Handle both old (4 values) and new (5 values) gym API
                step_result = test_env.step(action)
                if len(step_result) == 5:
                    obs, reward, terminated, truncated, info_step = step_result
                    done = terminated or truncated
                else:
                    obs, reward, done, info_step = step_result

                if done:
                    obs = test_env.reset()
                    break

            # Capture screenshot from the underlying environment
            underlying_env = test_env.envs[0]  # Get the first (and only) environment
            frame = underlying_env.render()

            # Handle different render output types
            if str(type(frame)) == "<class 'pygame.surface.Surface'>":
                import pygame
                frame_array = pygame.surfarray.array3d(frame)
                frame = np.transpose(frame_array, (1, 0, 2))
                frame = frame[:, :, ::-1]  # Convert BGR to RGB
            elif hasattr(frame, 'shape') and len(frame.shape) == 3:
                pass  # Already a valid RGB array
            elif hasattr(frame, '__array__'):
                frame = np.array(frame)
            else:
                print(f"  ⚠️  Warning: render() returned {type(frame)}, could not convert")
                test_env.close()
                continue

            # Ensure frame is uint8 format
            if frame.dtype != np.uint8:
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = frame.astype(np.uint8)

            # Save individual frame if requested
            if save_individual_frames:
                frame_path = f"{output_dir}/generation_{gen_num:02d}_design.png"
                Image.fromarray(frame).save(frame_path)
                screenshot_paths.append(frame_path)
                print(f"  💾 Saved frame to: {frame_path}")
            else:
                screenshot_paths.append(frame)

            # Update design info with frame
            info['frame'] = frame

            test_env.close()
            print(f"  ✅ Successfully captured Generation {gen_num}")

        except Exception as e:
            import traceback
            print(f"  ❌ Error rendering generation {gen_num}: {e}")
            print(f"  Traceback: {traceback.format_exc()}")
            continue

    if not any('frame' in info for info in design_info):
        print("❌ No screenshots captured successfully!")
        return

    # Create combined visualization
    print("\n📊 Creating combined evolution plot...")

    # Filter out designs without frames
    valid_designs = [info for info in design_info if 'frame' in info]
    valid_designs = [info for info in valid_designs if info['generation'] in [1, 5, 10]]
    n_designs = len(valid_designs)

    if n_designs == 0:
        print("❌ No valid frames to display!")
        return

    # Calculate grid size for subplots
    cols = min(4, n_designs)  # Max 4 columns
    rows = (n_designs + cols - 1) // cols  # Ceiling division

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    fig.suptitle(f'CMA-ES Design Evolution', fontsize=16, fontweight='bold')

    # Handle different subplot configurations
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])

    # Plot each design
    for i, info in enumerate(valid_designs):

        row = i // cols
        col = i % cols

        # Get the correct axis
        if rows == 1 and cols == 1:
            ax = axes[0, 0]
        elif rows == 1:
            ax = axes[0, col]
        elif cols == 1:
            ax = axes[row, 0]
        else:
            ax = axes[row, col]

        # Display the screenshot
        if save_individual_frames:
            frame_idx = design_info.index(info)
            if frame_idx < len(screenshot_paths):
                img = mpimg.imread(screenshot_paths[frame_idx])
                ax.imshow(img)
        else:
            ax.imshow(info['frame'])

        # Add title with generation and design parameters
        title = f"\nGen {info['generation']}\n"
        title += f"Mean Design: {info['mean_design']}\n"
        # title += f"Policy from: {info['closest_trained_design']}"
        ax.set_title(title, fontsize=16)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide extra subplots if any
    for i in range(n_designs, rows * cols):
        row = i // cols
        col = i % cols

        if rows == 1 and cols == 1:
            ax = axes[0, 0]
        elif rows == 1:
            ax = axes[0, col]
        elif cols == 1:
            ax = axes[row, 0]
        else:
            ax = axes[row, col]
        ax.set_visible(False)

    plt.tight_layout()

    # Save combined plot
    combined_path = f"{output_dir}/design_evolution_combined.png"
    plt.savefig(combined_path, dpi=200, bbox_inches='tight')
    print(f"📈 Combined evolution plot saved to: {combined_path}")
    plt.show()

    print(f"\n✅ Design evolution visualization complete!")
    print(f"📁 Individual frames saved to: {output_dir}/")
    print(f"📊 Combined plot saved to: {combined_path}")

def analyze_surrogate_predictions(experiment_id):
    """Analyze surrogate prediction accuracy over generations"""
    try:
        filepath = f"Experiments/{experiment_id}/Surrogate_Data/surrogate_predictions.json"

        with open(filepath, 'r') as f:
            stats = json.load(f)

        print("🔍 SURROGATE PREDICTION ACCURACY ANALYSIS")
        print("=" * 60)

        # Convert string keys back to integers
        generations = sorted([int(gen) for gen in stats.keys() if gen != '0'])  # Skip gen 0 (no predictions)

        if not generations:
            print("No prediction data found (surrogate predictions start from generation 1)")
            return

        # Calculate statistics for each generation
        all_errors = []
        all_uncertainties = []
        all_predictions = []
        all_actuals = []
        all_generations_labels = []  # Track which generation each point belongs to

        print("Per-Generation Analysis:")
        print("-" * 40)

        # Store Spearman coefficients for each generation
        spearman_coefficients = []
        spearman_generations = []

        for gen in generations:
            gen_str = str(gen)
            gen_data = stats[gen_str]

            designs = gen_data.get('designs', [])
            predictions = gen_data['predictions']
            actual_values = gen_data['actual_values']
            errors = gen_data['errors']
            uncertainties = gen_data['uncertainties']
            ucb_scores = gen_data['ucb_scores']

            if not predictions:  # Skip empty generations
                continue

            # Calculate metrics
            mean_error = np.mean(errors)
            std_error = np.std(errors) if len(errors) > 1 else 0
            mean_uncertainty = np.mean(uncertainties)
            mean_prediction = np.mean(predictions)
            mean_actual = np.mean(actual_values)

            # Relative error percentage
            relative_errors = [abs(p - a) / max(a, 1) * 100 for p, a in zip(predictions, actual_values)]
            mean_relative_error = np.mean(relative_errors)

            # Calculate Spearman rank coefficient for this generation
            if len(predictions) > 1:  # Need at least 2 points for correlation
                spearman_coeff, spearman_p = spearmanr(predictions, actual_values)
                spearman_coefficients.append(spearman_coeff)
                spearman_generations.append(gen)
            else:
                spearman_coeff = float('nan')

            print(f"\nGeneration {gen} ({len(predictions)} predictions):")
            print(f"  Mean Prediction: {mean_prediction:.1f}")
            print(f"  Mean Actual: {mean_actual:.1f}")
            print(f"  Mean Error: {mean_error:.1f} ± {std_error:.1f}")
            print(f"  Mean Relative Error: {mean_relative_error:.1f}%")
            print(f"  Mean Uncertainty: {mean_uncertainty:.1f}")

            if not np.isnan(spearman_coeff):
                print(f"  Spearman Rank Coefficient: {spearman_coeff:.3f}")

            if not designs:
                designs = [f"{i + 1}" for i in range(len(predictions))]

            # Individual predictions
            for i, (design, pred, actual, error, unc, ucb) in enumerate(
                    zip(designs, predictions, actual_values, errors, uncertainties, ucb_scores)):
                rel_error = abs(pred - actual) / max(actual, 1) * 100

                print(
                    f"   Design: {design} | Pred: {pred:.1f}±{unc:.1f} | Actual: {actual:.1f} | Error: {error:.1f} ({rel_error:.1f}%) | UCB: {ucb:.1f}")

            # Collect for overall stats
            all_errors.extend(errors)
            all_uncertainties.extend(uncertainties)
            all_predictions.extend(predictions)
            all_actuals.extend(actual_values)
            all_generations_labels.extend([gen] * len(predictions))  # Track generation for each point

        # Overall statistics
        print(f"\n📈 OVERALL STATISTICS:")
        print("-" * 30)
        print(f"Total predictions made: {len(all_errors)}")
        print(f"Mean absolute error: {np.mean(all_errors):.1f}")
        print(f"Std absolute error: {np.std(all_errors):.1f}")
        print(f"Mean uncertainty: {np.mean(all_uncertainties):.1f}")

        if len(all_errors) > 0:
            overall_relative_errors = [abs(p - a) / max(a, 1) * 100 for p, a in zip(all_predictions, all_actuals)]
            print(f"Mean relative error: {np.mean(overall_relative_errors):.1f}%")

            # R² calculation
            ss_res = np.sum((np.array(all_actuals) - np.array(all_predictions)) ** 2)
            ss_tot = np.sum((np.array(all_actuals) - np.mean(all_actuals)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            print(f"R² coefficient: {r2:.3f}")

            # Overall Spearman coefficient
            if len(all_predictions) > 1:
                from scipy.stats import spearmanr
                overall_spearman, overall_spearman_p = spearmanr(all_predictions, all_actuals)
                print(f"Overall Spearman rank coefficient: {overall_spearman:.3f}")

        # Create visualization
        if len(all_errors) > 0:
            # Set font sizes
            plt.rcParams.update({'font.size': 15})  # Increase base font size by 5 pts (from 10 to 15)

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            # fig.suptitle(f'Surrogate Prediction Analysis - Experiment {experiment_id}', fontsize=21, fontweight='bold')

            # Create colormap and markers for generations
            import matplotlib.cm as cm
            colors = cm.viridis(np.linspace(0, 1, len(generations)))
            generation_colors = {gen: colors[i] for i, gen in enumerate(generations)}

            # Define 5 different marker styles to distinguish consecutive generations
            marker_styles = ['o', 's', '^', 'D', 'v']
            generation_markers = {gen: marker_styles[i % len(marker_styles)] for i, gen in enumerate(generations)}

            # Plot 1: Predicted vs Actual (colored by generation with different markers)
            for gen in generations:
                gen_indices = [i for i, g in enumerate(all_generations_labels) if g == gen]
                if gen_indices:
                    gen_predictions = [all_predictions[i] for i in gen_indices]
                    gen_actuals = [all_actuals[i] for i in gen_indices]
                    axes[0, 0].scatter(gen_predictions, gen_actuals,
                                       color=generation_colors[gen],
                                       marker=generation_markers[gen],
                                       alpha=0.7,
                                       label=f'Gen {gen}',
                                       s=60,
                                       edgecolors='black',
                                       linewidths=0.5)

            min_val = min(min(all_predictions), min(all_actuals))
            max_val = max(max(all_predictions), max(all_actuals))
            axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)
            axes[0, 0].set_xlabel('Predicted Fitness', fontsize=15)
            axes[0, 0].set_ylabel('Actual Fitness', fontsize=15)
            axes[0, 0].set_title('Predicted vs Actual Fitness', fontsize=15, fontweight='bold')
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)

            # Plot 2: Error over generations
            gen_mean_errors = []
            gen_numbers = []
            for gen in generations:
                gen_str = str(gen)
                if stats[gen_str]['errors']:
                    gen_mean_errors.append(np.mean(stats[gen_str]['errors']))
                    gen_numbers.append(gen)

            if gen_numbers:
                axes[0, 1].plot(gen_numbers, gen_mean_errors, 'o-', linewidth=2, markersize=8)
                axes[0, 1].set_xlabel('Generation', fontsize=15)
                axes[0, 1].set_ylabel('Mean Absolute Error', fontsize=15)
                axes[0, 1].set_title('Prediction Error Over Generations', fontsize=15, fontweight='bold')
                axes[0, 1].grid(True, alpha=0.3)

            # Plot 3: Error vs Uncertainty (colored by generation with different markers)
            for gen in generations:
                gen_indices = [i for i, g in enumerate(all_generations_labels) if g == gen]
                if gen_indices:
                    gen_uncertainties = [all_uncertainties[i] for i in gen_indices]
                    gen_errors = [all_errors[i] for i in gen_indices]
                    axes[1, 0].scatter(gen_uncertainties, gen_errors,
                                       color=generation_colors[gen],
                                       marker=generation_markers[gen],
                                       alpha=0.7,
                                       label=f'Gen {gen}',
                                       s=60,
                                       edgecolors='black',
                                       linewidths=0.5)

            axes[1, 0].set_xlabel('Prediction Uncertainty', fontsize=15)
            axes[1, 0].set_ylabel('Absolute Error', fontsize=15)
            axes[1, 0].set_title('Error vs Uncertainty', fontsize=15, fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)

            # Add correlation coefficient
            if len(all_uncertainties) > 1:
                correlation = np.corrcoef(all_uncertainties, all_errors)[0, 1]
                axes[1, 0].text(0.05, 0.95, f'Correlation: {correlation:.3f}',
                                transform=axes[1, 0].transAxes,
                                bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8),
                                fontsize=13)

            # Plot 4: Uncertainty over generations
            gen_mean_uncertainties = []
            for gen in generations:
                gen_str = str(gen)
                if stats[gen_str]['uncertainties']:
                    gen_mean_uncertainties.append(np.mean(stats[gen_str]['uncertainties']))

            if gen_numbers:
                axes[1, 1].plot(gen_numbers, gen_mean_uncertainties, 's-', color='orange', linewidth=2, markersize=8)
                axes[1, 1].set_xlabel('Generation', fontsize=15)
                axes[1, 1].set_ylabel('Mean Uncertainty', fontsize=15)
                axes[1, 1].set_title('Prediction Uncertainty Over Generations', fontsize=15, fontweight='bold')
                axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()

            # Save plot
            plot_path = f"Experiments/{experiment_id}/Surrogate_Data/surrogate_analysis.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"\n💾 Analysis plot saved to {plot_path}")
            plt.show()

            # NEW SEPARATE PLOT: Spearman Rank Coefficient Over Generations
            if spearman_coefficients and spearman_generations:
                fig2, ax2 = plt.subplots(figsize=(10, 6))

                ax2.plot(spearman_generations, spearman_coefficients, 'D-',
                         color='darkred', linewidth=3, markersize=10,
                         markerfacecolor='red', markeredgecolor='darkred',
                         markeredgewidth=2, alpha=0.8)

                ax2.set_xlabel('Generation', fontsize=15)
                ax2.set_ylabel('Spearman Rank Coefficient', fontsize=15)
                ax2.set_title('Spearman Rank Coefficient Over Generations', fontsize=16, fontweight='bold')
                ax2.grid(True, alpha=0.3)
                ax2.set_ylim(-1.1, 1.1)  # Spearman coefficient ranges from -1 to 1

                # Add horizontal lines at key values
                ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
                ax2.axhline(y=1, color='green', linestyle='--', alpha=0.5, linewidth=1)
                ax2.axhline(y=-1, color='red', linestyle='--', alpha=0.5, linewidth=1)

                # Add text annotations for interpretation
                ax2.text(0.02, 0.98, 'Perfect Positive Rank Correlation', transform=ax2.transAxes,
                         verticalalignment='top', fontsize=12, alpha=0.7)
                ax2.text(0.02, 0.52, 'No Rank Correlation', transform=ax2.transAxes,
                         verticalalignment='center', fontsize=12, alpha=0.7)
                ax2.text(0.02, 0.02, 'Perfect Negative Rank Correlation', transform=ax2.transAxes,
                         verticalalignment='bottom', fontsize=12, alpha=0.7)

                # # Highlight the mean value
                # mean_spearman = np.mean(spearman_coefficients)
                # ax2.axhline(y=mean_spearman, color='blue', linestyle=':', alpha=0.8, linewidth=2)
                # # ax2.text(0.98, mean_spearman + 0.05, f'Mean: {mean_spearman:.3f}',
                #          transform=ax2.get_yaxis_transform(), horizontalalignment='right',
                #          fontsize=13, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8))

                plt.tight_layout()

                # Save separate Spearman plot
                spearman_plot_path = f"Experiments/{experiment_id}/Surrogate_Data/spearman_rank_analysis.png"
                plt.savefig(spearman_plot_path, dpi=300, bbox_inches='tight')
                print(f"📊 Spearman rank analysis plot saved to {spearman_plot_path}")
                plt.show()

        return stats

    except FileNotFoundError as e:
        print(f"No surrogate prediction data found for experiment {experiment_id}")
        print("Make sure you've run an optimization first and that it generated predictions.")
        print(e)
        return None

def average_spearman_over_seeds(experiment_id, n_seeds=5):

    from collections import defaultdict
    # Dictionary to store Spearman coefficients for each generation across all seeds
    spearman_by_generation = defaultdict(list)

    for run in range(n_seeds):
        filepath = f"Experiments/{experiment_id}/surrogate_run{run}/Surrogate_Data/surrogate_predictions.json"

        try:
            with open(filepath, 'r') as f:
                stats = json.load(f)
        except FileNotFoundError:
            print(f"Warning: File not found for run {run}: {filepath}")
            continue

        # Convert string keys back to integers
        generations = sorted([int(gen) for gen in stats.keys() if gen != '0'])  # Skip gen 0 (no predictions)

        # Store Spearman coefficients for each generation in this run
        for gen in generations:
            gen_str = str(gen)
            gen_data = stats[gen_str]

            predictions = gen_data['predictions']
            actual_values = gen_data['actual_values']

            # Calculate Spearman rank coefficient for this generation
            spearman_coeff, spearman_p = spearmanr(predictions, actual_values)
            spearman_by_generation[gen].append(spearman_coeff)

    # Calculate average and standard deviation for each generation
    generations = sorted(spearman_by_generation.keys())
    avg_spearman_coefficients = []
    std_spearman_coefficients = []

    print("Per-Generation Analysis:")
    print("-" * 40)

    for gen in generations:
        coeffs = spearman_by_generation[gen]
        avg_coeff = np.mean(coeffs)
        std_coeff = np.std(coeffs)

        avg_spearman_coefficients.append(avg_coeff)
        std_spearman_coefficients.append(std_coeff)

        print(f"Generation {gen}: Mean Spearman = {avg_coeff:.3f} ± {std_coeff:.3f} (n={len(coeffs)} seeds)")

    # Create the plot optimized for LaTeX half-page
    fig2, ax2 = plt.subplots(figsize=(6, 4.5))  # Reduced from (12, 8)

    # Plot with error bars
    ax2.errorbar(generations, avg_spearman_coefficients, yerr=std_spearman_coefficients,
                 fmt='D-', color='darkred', linewidth=2, markersize=6,  # Reduced linewidth and markersize
                 markerfacecolor='red', markeredgecolor='darkred',
                 markeredgewidth=1.5, alpha=0.8, capsize=5, capthick=1.5,  # Reduced cap size and thickness
                 label=f'Mean ± Std (n={n_seeds} seeds)')

    # Also plot individual seed data as lighter points for reference
    for gen in generations:
        coeffs = spearman_by_generation[gen]
        ax2.scatter([gen] * len(coeffs), coeffs, alpha=0.3, color='lightcoral', s=20)  # Reduced scatter size

    ax2.set_xlabel('Generation', fontsize=12)  # Reduced from 15
    ax2.set_ylabel('Spearman Rank Coefficient', fontsize=12)  # Reduced from 15
    ax2.set_title(f'CMA-ES Surrogate Spearman Rank Coefficient \n Over Generations (Average across {n_seeds} seeds)',
                  fontsize=13, fontweight='bold')  # Reduced from 16
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-1.1, 1.1)  # Spearman coefficient ranges from -1 to 1
    ax2.legend(fontsize=10)  # Reduced from 12
    ax2.tick_params(axis='both', which='major', labelsize=10)  # Added tick label size

    # Add horizontal lines at key values
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
    ax2.axhline(y=1, color='green', linestyle='--', alpha=0.5, linewidth=1)
    ax2.axhline(y=-1, color='red', linestyle='--', alpha=0.5, linewidth=1)

    # Simplified text annotations (smaller and fewer)
    ax2.text(0.02, 0.98, 'Perfect Positive (ρ=1)', transform=ax2.transAxes,
             verticalalignment='top', fontsize=9, alpha=0.7)  # Reduced font size and simplified text
    ax2.text(0.02, 0.52, 'No Correlation (ρ=0)', transform=ax2.transAxes,
             verticalalignment='center', fontsize=9, alpha=0.7)  # Simplified text
    ax2.text(0.02, 0.02, 'Perfect Negative (ρ=-1)', transform=ax2.transAxes,
             verticalalignment='bottom', fontsize=9, alpha=0.7)  # Simplified text

    # Highlight the overall mean value
    overall_mean_spearman = np.mean(avg_spearman_coefficients)
    ax2.axhline(y=overall_mean_spearman, color='blue', linestyle=':', alpha=0.8, linewidth=2)

    # Optional: Add overall mean annotation (commented out to reduce clutter for half-page)
    # ax2.text(0.98, overall_mean_spearman + 0.05, f'Mean: {overall_mean_spearman:.3f}',
    #          transform=ax2.get_yaxis_transform(), horizontalalignment='right',
    #          fontsize=10, bbox=dict(boxstyle="round,pad=0.2", facecolor='lightblue', alpha=0.8))

    plt.tight_layout()

    # Save separate Spearman plot
    spearman_plot_path = f"Experiments/{experiment_id}/spearman_rank_analysis_averaged.png"
    plt.savefig(spearman_plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Averaged Spearman rank analysis plot saved to {spearman_plot_path}")
    plt.show()

def print_experiment_config(experiment_id):
    """Print experiment configuration in a formatted way"""
    try:
        config_path = f"Experiments/{experiment_id}/experiment_config.json"

        if not os.path.exists(config_path):
            print(f"❌ No configuration file found for experiment {experiment_id}")
            print(f"   Expected location: {config_path}")
            return

        with open(config_path, 'r') as f:
            config = json.load(f)

        print(f"\n{'=' * 60}")
        print(f"🔧 CMA-ES EXPERIMENT {experiment_id} CONFIGURATION")
        print(f"{'=' * 60}")

        # Experiment Metadata
        metadata = config.get('experiment_metadata', {})
        print(f"\n📊 **EXPERIMENT METADATA**")
        print(f"   Experiment ID: {metadata.get('experiment_id', 'N/A')}")
        print(f"   Timestamp: {metadata.get('timestamp', 'N/A')}")
        print(f"   Shape Name: {metadata.get('shape_name', 'N/A')}")
        print(f"   Vertex Coordinates: {metadata.get('vertex', 'N/A')}")

        # Co-Design Parameters
        codesign_params = config.get('co_design_parameters', {})
        print(f"\n🧬 **CMA-ES PARAMETERS**")
        print(f"   Initial Samples: **{codesign_params.get('INITIAL_SAMPLES', 'N/A')}**")
        print(f"   CMA-ES Population Size: **{codesign_params.get('CMAES_POPULATION_SIZE', 'N/A')}**")
        print(f"   CMA-ES Initial Sigma: **{codesign_params.get('CMAES_SIGMA', 'N/A')}**")
        print(f"   Number of Generations: **{codesign_params.get('NUM_GENERATIONS', 'N/A')}**")
        print(f"   UCB Kappa: **{codesign_params.get('UCB_KAPPA', 'N/A')}**")
        print(f"   Bounds Weight: **{codesign_params.get('CMAES_BOUNDS_WEIGHT', 'N/A')}**")

        # Surrogate Filtering
        surrogate_params = config.get('surrogate_filtering', {})
        print(f"\n🎯 **SURROGATE FILTERING**")
        print(f"   Min Predicted Fitness: **{surrogate_params.get('MIN_PREDICTED_FITNESS', 'N/A')}**")
        print(f"   Max Policies Per Generation: **{surrogate_params.get('MAX_POLICIES_PER_GENERATION', 'N/A')}**")

        # Neural Network Parameters
        nn_params = config.get('neural_network_parameters', {})
        print(f"\n🧠 **NEURAL NETWORK PARAMETERS**")
        print(f"   Hidden Layer Sizes: **{nn_params.get('NN_HIDDEN_SIZES', 'N/A')}**")
        print(f"   Learning Rate: **{nn_params.get('NN_LEARNING_RATE', 'N/A')}**")
        print(f"   Batch Size: **{nn_params.get('NN_BATCH_SIZE', 'N/A')}**")
        print(f"   Training Epochs: **{nn_params.get('NN_EPOCHS', 'N/A')}**")
        print(f"   Dropout Rate: **{nn_params.get('NN_DROPOUT', 'N/A')}**")
        print(f"   Ensemble Size: **{nn_params.get('NN_ENSEMBLE_SIZE', 'N/A')}**")

        # Design Bounds
        bounds = config.get('design_bounds', {})
        print(f"\n📐 **DESIGN PARAMETER BOUNDS**")
        for param_name, (min_val, max_val) in bounds.items():
            print(f"   {param_name}: **[{min_val}, {max_val}]**")

        print(f"\n{'=' * 60}")

        # Calculate total possible designs (rough estimate)
        total_combinations = 1
        for param_name, (min_val, max_val) in bounds.items():
            total_combinations *= (max_val - min_val + 1)

        print(f"📈 **SEARCH SPACE ANALYSIS**")
        print(f"   Approximate total design combinations: **{total_combinations:,}**")
        print(
            f"   Designs to be trained: **{codesign_params.get('INITIAL_SAMPLES', 0) + codesign_params.get('NUM_GENERATIONS', 0) * codesign_params.get('MAX_POLICIES_PER_GENERATION', 0)}**")

        coverage_percentage = ((codesign_params.get('INITIAL_SAMPLES', 0) +
                                codesign_params.get('NUM_GENERATIONS', 0) *
                                surrogate_params.get('MAX_POLICIES_PER_GENERATION', 0)) / total_combinations) * 100
        print(f"   Search space coverage: **{coverage_percentage:.6f}%**")

        print(f"\n{'=' * 60}\n")

    except FileNotFoundError:
        print(f"❌ Configuration file not found for experiment {experiment_id}")
        print(f"   Make sure the experiment has been run and saved properly.")
    except json.JSONDecodeError as e:
        print(f"❌ Error reading configuration file: {e}")
    except Exception as e:
        print(f"❌ Unexpected error reading configuration: {e}")

def run_controlled_comparison(base_experiment_id, n_runs=3, symmetry=False):
    """Run both methods with controlled seeds for fair comparison"""

    print(f"🔬 RUNNING CONTROLLED COMPARISON ({n_runs} runs each)")
    print("=" * 60)

    surrogate_results = []
    baseline_results = []

    # Use same seeds for both methods to ensure fair comparison
    base_seeds = [51 + i for i in range(n_runs)]

    for run in range(n_runs):
        seed = base_seeds[run]
        print(f"\n🔄 RUN {run + 1}/{n_runs} (seed={seed})")
        print("-" * 40)

        # Set seeds for reproducibility
        set_all_seeds(seed)

        # Run surrogate version
        print("🧠 Running SURROGATE method...")
        surrogate_exp_id = f"Comparisons/{base_experiment_id}/surrogate_run{run}"
        surrogate_exp = CMAESCoDesign(surrogate_exp_id, symmetry=symmetry, seed=seed)
        surrogate_design, surrogate_fitness = surrogate_exp.run_optimization(base_seed=seed)

        surrogate_results.append({
            'experiment_id': surrogate_exp_id,
            'final_fitness': surrogate_fitness,
            'design': surrogate_design,
            'designs_trained': len(surrogate_exp.trained_designs),
            'method': 'surrogate'
        })

        analyze_results(surrogate_exp_id)
        analyze_surrogate_predictions(surrogate_exp_id)

        # Reset seeds to same values for fair comparison
        set_all_seeds(seed)

        # Run baseline version
        print("🎲 Running BASELINE method...")
        baseline_exp_id = f"Comparisons/{base_experiment_id}/baseline_run{run}"
        baseline_exp = BaselineCMAESCoDesign(baseline_exp_id, symmetry=symmetry, seed=seed)
        baseline_design, baseline_fitness = baseline_exp.run_optimization(base_seed=seed)
        baseline_results.append({
            'experiment_id': baseline_exp_id,
            'final_fitness': baseline_fitness,
            'design': baseline_design,
            'designs_trained': len(baseline_exp.trained_designs),
            'method': 'baseline'
        })

        analyze_results(baseline_exp_id)

        print(f"Run {run + 1} Results:")
        print(f"  Surrogate: {surrogate_fitness:.2f} ({len(surrogate_exp.trained_designs)} designs)")
        print(f"  Baseline:  {baseline_fitness:.2f} ({len(baseline_exp.trained_designs)} designs)")

    # Analyze results
    analyze_comparison_results(surrogate_results, baseline_results, base_experiment_id)

    return surrogate_results, baseline_results

def analyze_comparison_results(surrogate_results, baseline_results, base_experiment_id):
    """Analyze and compare results from both methods"""

    print(f"\n📊 COMPARISON ANALYSIS")
    print("=" * 50)

    # Extract fitness values
    surrogate_fitness = [r['final_fitness'] for r in surrogate_results]
    baseline_fitness = [r['final_fitness'] for r in baseline_results]

    surrogate_designs_trained = [r['designs_trained'] for r in surrogate_results]
    baseline_designs_trained = [r['designs_trained'] for r in baseline_results]

    # Basic statistics
    print(f"📈 FINAL FITNESS COMPARISON:")
    print(f"  Surrogate: {np.mean(surrogate_fitness):.1f} ± {np.std(surrogate_fitness):.1f}")
    print(f"  Baseline:  {np.mean(baseline_fitness):.1f} ± {np.std(baseline_fitness):.1f}")
    print(f"  Improvement: {np.mean(surrogate_fitness) - np.mean(baseline_fitness):+.1f}")

    print(f"\n🎯 SAMPLE EFFICIENCY:")
    print(
        f"  Surrogate designs trained: {np.mean(surrogate_designs_trained):.1f} ± {np.std(surrogate_designs_trained):.1f}")
    print(
        f"  Baseline designs trained:  {np.mean(baseline_designs_trained):.1f} ± {np.std(baseline_designs_trained):.1f}")

    # Calculate sample efficiency (fitness per design trained)
    surrogate_efficiency = [f / d for f, d in zip(surrogate_fitness, surrogate_designs_trained)]
    baseline_efficiency = [f / d for f, d in zip(baseline_fitness, baseline_designs_trained)]

    print(f"\n⚡ EFFICIENCY (Fitness per Design Trained):")
    print(f"  Surrogate: {np.mean(surrogate_efficiency):.2f} ± {np.std(surrogate_efficiency):.2f}")
    print(f"  Baseline:  {np.mean(baseline_efficiency):.2f} ± {np.std(baseline_efficiency):.2f}")

    # Statistical significance test
    from scipy import stats

    # Test for final fitness
    fitness_t_stat, fitness_p_value = stats.ttest_ind(surrogate_fitness, baseline_fitness)
    print(f"\n🧮 STATISTICAL TESTS:")
    print(f"  Final Fitness t-test: t={fitness_t_stat:.3f}, p={fitness_p_value:.4f}")

    # Test for efficiency
    eff_t_stat, eff_p_value = stats.ttest_ind(surrogate_efficiency, baseline_efficiency)
    print(f"  Efficiency t-test: t={eff_t_stat:.3f}, p={eff_p_value:.4f}")

    # Effect size (Cohen's d)
    def cohens_d(group1, group2):
        pooled_std = np.sqrt(((len(group1) - 1) * np.var(group1, ddof=1) +
                              (len(group2) - 1) * np.var(group2, ddof=1)) /
                             (len(group1) + len(group2) - 2))
        return (np.mean(group1) - np.mean(group2)) / pooled_std

    fitness_effect_size = cohens_d(surrogate_fitness, baseline_fitness)
    efficiency_effect_size = cohens_d(surrogate_efficiency, baseline_efficiency)

    print(f"  Effect size (Cohen's d):")
    print(f"    Final Fitness: {fitness_effect_size:.3f}")
    print(f"    Efficiency: {efficiency_effect_size:.3f}")

    # Create visualization
    create_comparison_plots(surrogate_results, baseline_results, base_experiment_id)

    # Save comparison results
    save_comparison_results(surrogate_results, baseline_results, base_experiment_id)

def average_comparison_seeds_cmaes(base_experiment_id, n_runs=3):
    """Average results from multiple CMA-ES comparison runs with statistical significance testing"""

    import scipy.stats as stats  # Add this import for statistical testing

    # Store data for each run
    surrogate_data = []
    baseline_data = []

    for run in range(n_runs):
        surrogate_exp_id = f"{base_experiment_id}/surrogate_run{run}"
        baseline_exp_id = f"{base_experiment_id}/baseline_run{run}"

        try:
            # Load generation progression
            surrogate_generation_files = [f for f in os.listdir(f"Experiments/{surrogate_exp_id}/evolution_data")
                                          if f.startswith("generation_") and f.endswith(".pkl")]

            baseline_generation_files = [f for f in os.listdir(f"Experiments/{baseline_exp_id}/evolution_data")
                                         if f.startswith("generation_") and f.endswith(".pkl")]

            # Get per generation data for this run
            surrogate_gens, surrogate_avg, surrogate_best, surrogate_designs = return_averages_cmaes(
                surrogate_generation_files, surrogate_exp_id)
            baseline_gens, baseline_avg, baseline_best, baseline_designs = return_averages_cmaes(
                baseline_generation_files, baseline_exp_id)

            surrogate_data.append({
                'generations': surrogate_gens,
                'avg_fitness': surrogate_avg,
                'best_fitness': surrogate_best,
                'designs_trained': surrogate_designs
            })

            baseline_data.append({
                'generations': baseline_gens,
                'avg_fitness': baseline_avg,
                'best_fitness': baseline_best,
                'designs_trained': baseline_designs
            })

            print(f"Loaded run {run}: Surrogate {len(surrogate_gens)} gens, Baseline {len(baseline_gens)} gens")

        except Exception as e:
            print(f"Error loading run {run}: {e}")
            continue

    if not surrogate_data or not baseline_data:
        print("No valid data loaded!")
        return

    # Find common generations across all runs
    all_surrogate_generations = [set(run_data['generations']) for run_data in surrogate_data]
    all_baseline_generations = [set(run_data['generations']) for run_data in baseline_data]

    # Use intersection of all generation sets
    common_surrogate_gens = sorted(set.intersection(*all_surrogate_generations))
    common_baseline_gens = sorted(set.intersection(*all_baseline_generations))
    common_generations = sorted(set.intersection(set(common_surrogate_gens), set(common_baseline_gens)))

    print(f"Common generations across all runs: {common_generations}")

    # Initialize arrays to store aggregated data
    surrogate_avg_means = []
    surrogate_avg_stds = []
    surrogate_best_means = []
    surrogate_best_stds = []
    surrogate_designs_means = []
    surrogate_designs_stds = []

    baseline_avg_means = []
    baseline_avg_stds = []
    baseline_best_means = []
    baseline_best_stds = []
    baseline_designs_means = []
    baseline_designs_stds = []

    # Store raw data for statistical testing
    significance_stars = []

    # For each common generation, collect data across all seeds
    for gen in common_generations:
        # Collect surrogate data for this generation across all runs
        surr_avg_gen = []
        surr_best_gen = []
        surr_designs_gen = []

        for run_data in surrogate_data:
            if gen in run_data['generations']:
                gen_idx = run_data['generations'].index(gen)
                surr_avg_gen.append(run_data['avg_fitness'][gen_idx])
                surr_best_gen.append(run_data['best_fitness'][gen_idx])
                surr_designs_gen.append(run_data['designs_trained'][gen_idx])

        # Collect baseline data for this generation across all runs
        base_avg_gen = []
        base_best_gen = []
        base_designs_gen = []

        for run_data in baseline_data:
            if gen in run_data['generations']:
                gen_idx = run_data['generations'].index(gen)
                base_avg_gen.append(run_data['avg_fitness'][gen_idx])
                base_best_gen.append(run_data['best_fitness'][gen_idx])
                base_designs_gen.append(run_data['designs_trained'][gen_idx])

        # Statistical significance testing for best fitness
        if len(surr_best_gen) > 1 and len(base_best_gen) > 1:
            # Perform one-tailed t-test (surrogate > baseline)
            t_stat, p_value = stats.ttest_ind(surr_best_gen, base_best_gen, alternative='greater')

            # Determine number of stars based on p-value
            if p_value <= 0.001:
                stars = "***"
            elif p_value <= 0.01:
                stars = "**"
            elif p_value <= 0.05:
                stars = "*"
            else:
                stars = ""
        else:
            stars = ""

        significance_stars.append(stars)

        # Calculate means and stds for this generation
        surrogate_avg_means.append(np.mean(surr_avg_gen))
        surrogate_avg_stds.append(np.std(surr_avg_gen))
        surrogate_best_means.append(np.mean(surr_best_gen))
        surrogate_best_stds.append(np.std(surr_best_gen))
        surrogate_designs_means.append(np.mean(surr_designs_gen))
        surrogate_designs_stds.append(np.std(surr_designs_gen))

        baseline_avg_means.append(np.mean(base_avg_gen))
        baseline_avg_stds.append(np.std(base_avg_gen))
        baseline_best_means.append(np.mean(base_best_gen))
        baseline_best_stds.append(np.std(base_best_gen))
        baseline_designs_means.append(np.mean(base_designs_gen))
        baseline_designs_stds.append(np.std(base_designs_gen))

    # Calculate shared y-axis limits for consistent scaling
    all_avg_values = surrogate_avg_means + baseline_avg_means + surrogate_best_means + baseline_best_means
    all_designs_values = surrogate_designs_means + baseline_designs_means

    fitness_min = min(all_avg_values) * 0.95
    fitness_max = max(all_avg_values) * 1.05
    designs_max = max(all_designs_values) * 1.1

    # Create side-by-side subplots optimized for LaTeX
    fig, (ax1_baseline, ax1_surrogate) = plt.subplots(1, 2, figsize=(12, 5))  # Reduced from (20, 8)

    # === BASELINE SUBPLOT (LEFT) ===
    # Fitness data
    ax1_baseline.errorbar(common_generations, baseline_avg_means, yerr=baseline_avg_stds,
                          label=f'Average Fitness ± Std (n={len(baseline_data)})',
                          marker='o', capsize=4, color='blue', alpha=0.7, markersize=5)

    ax1_baseline.errorbar(common_generations, baseline_best_means, yerr=baseline_best_stds,
                          label=f'Best Fitness ± Std (n={len(baseline_data)})',
                          marker='s', capsize=3, color='red', linewidth=2, markersize=5)

    ax1_baseline.set_xlabel('Generation', fontsize=12)  # Reduced from 18
    ax1_baseline.set_ylabel('Fitness', fontsize=12, color='black')  # Reduced from 18
    ax1_baseline.tick_params(axis='y', labelcolor='black', labelsize=10)  # Reduced from 16
    ax1_baseline.tick_params(axis='x', labelsize=10)  # Reduced from 16
    ax1_baseline.grid(True, alpha=0.3)
    ax1_baseline.set_ylim(14000, 28000)
    ax1_baseline.set_title('Baseline Method', fontsize=13, fontweight='bold')  # Reduced from 18

    # Designs trained (right y-axis for baseline)
    ax2_baseline = ax1_baseline.twinx()
    ax2_baseline.errorbar(common_generations, baseline_designs_means, yerr=baseline_designs_stds,
                          linestyle='--', marker='v', label='Designs Trained',
                          linewidth=2, color='green', alpha=0.7, capsize=3, markersize=4)
    ax2_baseline.set_ylabel('Cumulative Designs Trained', fontsize=12, color='green')  # Reduced from 18
    ax2_baseline.tick_params(axis='y', labelcolor='green', labelsize=10)  # Reduced from 16
    ax2_baseline.set_ylim(0, designs_max)

    # Baseline legend
    lines1_b, labels1_b = ax1_baseline.get_legend_handles_labels()
    lines2_b, labels2_b = ax2_baseline.get_legend_handles_labels()
    ax1_baseline.legend(lines1_b + lines2_b, labels1_b + labels2_b, fontsize=9, loc='lower right')  # Reduced from 14

    # === SURROGATE SUBPLOT (RIGHT) ===
    # Fitness data
    ax1_surrogate.errorbar(common_generations, surrogate_avg_means, yerr=surrogate_avg_stds,
                           label=f'Average Fitness ± Std (n={len(surrogate_data)})',
                           marker='o', capsize=4, color='blue', alpha=0.7, markersize=5)

    ax1_surrogate.errorbar(common_generations, surrogate_best_means, yerr=surrogate_best_stds,
                           label=f'Best Fitness ± Std (n={len(surrogate_data)})',
                           marker='s', capsize=3, color='red', linewidth=2, markersize=5)

    # Add significance stars above the best fitness points
    for i, (gen, best_mean, stars) in enumerate(zip(common_generations, surrogate_best_means, significance_stars)):
        if stars:  # Only add annotation if there are stars
            # Position stars slightly above the error bars
            y_pos = best_mean + surrogate_best_stds[i] + (fitness_max - fitness_min) * 0.03
            ax1_surrogate.annotate(stars, (gen, y_pos), ha='center', va='bottom',
                                   fontsize=11, fontweight='bold', color='black')  # Reduced from 16

    ax1_surrogate.set_xlabel('Generation', fontsize=12)  # Reduced from 18
    ax1_surrogate.set_ylabel('Fitness', fontsize=12, color='black')  # Reduced from 18
    ax1_surrogate.tick_params(axis='y', labelcolor='black', labelsize=10)  # Reduced from 16
    ax1_surrogate.tick_params(axis='x', labelsize=10)  # Reduced from 16
    ax1_surrogate.grid(True, alpha=0.3)
    ax1_surrogate.set_ylim(14000, 28000)
    ax1_surrogate.set_title('Surrogate Method', fontsize=13, fontweight='bold')  # Reduced from 18

    # Designs trained (right y-axis for surrogate)
    ax2_surrogate = ax1_surrogate.twinx()
    ax2_surrogate.errorbar(common_generations, surrogate_designs_means, yerr=surrogate_designs_stds,
                           linestyle='--', marker='^', label='Designs Trained',
                           linewidth=2, color='green', alpha=0.7, capsize=3, markersize=4)
    ax2_surrogate.set_ylabel('Cumulative Designs Trained', fontsize=12, color='green')  # Reduced from 18
    ax2_surrogate.tick_params(axis='y', labelcolor='green', labelsize=10)  # Reduced from 16
    ax2_surrogate.set_ylim(0, designs_max)

    # Surrogate legend with significance explanation
    lines1_s, labels1_s = ax1_surrogate.get_legend_handles_labels()
    lines2_s, labels2_s = ax2_surrogate.get_legend_handles_labels()

    # Add significance legend explanation
    legend_labels = labels1_s + labels2_s + ['* p≤0.05, ** p≤0.01, *** p≤0.001']
    legend_handles = lines1_s + lines2_s + [plt.Line2D([0], [0], color='black', linewidth=0, marker='*', markersize=8)]

    ax1_surrogate.legend(legend_handles, legend_labels, fontsize=9, loc='lower right')  # Reduced from 12

    # Overall figure title
    fig.suptitle(f'CMA-ES Fitness Evolution Comparison Across {n_runs} Seeds',
                 fontsize=14, fontweight='bold', y=0.98)  # Reduced from 20, adjusted y position
    plt.tight_layout()

    # Save plot
    os.makedirs(f"Experiments/{base_experiment_id}", exist_ok=True)
    plot_path = f"Experiments/{base_experiment_id}/seed_averaged_fitness_evolution.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nAverage fitness evolution plot saved to: {plot_path}")

    plt.show()

    # Create side-by-side subplots optimized for LaTeX
    fig, (ax1_baseline) = plt.subplots(1, 1, figsize=(7.5, 5))  # Reduced from (20, 8)

    # === BASELINE SUBPLOT (LEFT) ===
    # Fitness data
    ax1_baseline.errorbar(common_generations, baseline_avg_means, yerr=baseline_avg_stds,
                          label=f'Average Fitness ± Std (n={len(baseline_data)})',
                          marker='o', capsize=4, color='blue', alpha=0.7, markersize=5)

    ax1_baseline.errorbar(common_generations, baseline_best_means, yerr=baseline_best_stds,
                          label=f'Best Fitness ± Std (n={len(baseline_data)})',
                          marker='s', capsize=3, color='red', linewidth=2, markersize=5)

    ax1_baseline.set_xlabel('Generation', fontsize=14)  # Reduced from 18
    ax1_baseline.set_ylabel('Fitness', fontsize=14, color='black')  # Reduced from 18
    ax1_baseline.tick_params(axis='y', labelcolor='black', labelsize=12)  # Reduced from 16
    ax1_baseline.tick_params(axis='x', labelsize=12)  # Reduced from 16
    ax1_baseline.grid(True, alpha=0.3)
    ax1_baseline.set_ylim(10000, 30000)
    ax1_baseline.set_title('Population Fitness Evolution\nAveraged over 9 Seeds', fontsize=14, fontweight='bold')  # Reduced from 18

    # Designs trained (right y-axis for baseline)
    ax2_baseline = ax1_baseline.twinx()
    ax2_baseline.errorbar(common_generations, baseline_designs_means, yerr=baseline_designs_stds,
                          linestyle='--', marker='v', label='Designs Trained',
                          linewidth=2, color='green', alpha=0.7, capsize=3, markersize=4)
    ax2_baseline.set_ylabel('Cumulative Designs Trained', fontsize=14, color='green')  # Reduced from 18
    ax2_baseline.tick_params(axis='y', labelcolor='green', labelsize=12)  # Reduced from 16
    ax2_baseline.set_ylim(0, designs_max)

    # Baseline legend
    lines1_b, labels1_b = ax1_baseline.get_legend_handles_labels()
    lines2_b, labels2_b = ax2_baseline.get_legend_handles_labels()
    ax1_baseline.legend(lines1_b + lines2_b, labels1_b + labels2_b, fontsize=12, loc='lower right')  # Reduced from 14

    plt.tight_layout()
    plt.show()

    # Print summary statistics
    print(f"\n=== CROSS-SEED CMA-ES COMPARISON SUMMARY ===")
    print(f"Number of seeds: {len(surrogate_data)}")
    print(f"Common generations: {len(common_generations)}")

    # Print significance summary
    significant_generations = [gen for gen, stars in zip(common_generations, significance_stars) if stars]
    if significant_generations:
        print(f"\nGenerations with significant surrogate advantage:")
        for gen, stars in zip(common_generations, significance_stars):
            if stars:
                print(f"  Generation {gen}: {stars}")
    else:
        print("\nNo generations showed significant surrogate advantage")

    if common_generations:
        final_gen_idx = -1
        print(f"\nFinal Generation ({common_generations[final_gen_idx]}):")
        print(f"  Surrogate Best: {surrogate_best_means[final_gen_idx]:.1f} ± {surrogate_best_stds[final_gen_idx]:.1f}")
        print(f"  Baseline Best:  {baseline_best_means[final_gen_idx]:.1f} ± {baseline_best_stds[final_gen_idx]:.1f}")
        print(f"  Improvement: {surrogate_best_means[final_gen_idx] - baseline_best_means[final_gen_idx]:+.1f}")
        print(
            f"  Significance: {significance_stars[final_gen_idx] if significance_stars[final_gen_idx] else 'Not significant'}")

        print(f"\nDesigns Trained:")
        print(
            f"  Surrogate: {surrogate_designs_means[final_gen_idx]:.1f} ± {surrogate_designs_stds[final_gen_idx]:.1f}")
        print(f"  Baseline:  {baseline_designs_means[final_gen_idx]:.1f} ± {baseline_designs_stds[final_gen_idx]:.1f}")

    return (common_generations, surrogate_avg_means, surrogate_avg_stds, surrogate_best_means,
            baseline_avg_means, baseline_avg_stds, baseline_best_means, significance_stars)

def return_averages_cmaes(generation_files, experiment_id):
    """Extract average data from CMA-ES generation files"""

    generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    # Data for plotting
    generations = []
    mean_fitnesses = []
    best_fitnesses = []
    designs_trained_cum = []

    # Accumulate all fitness values like in the original analyze_results
    fitnesses = []

    for gen_file in generation_files:
        try:
            with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                gen_data = pickle.load(f)

            gen_num = gen_data['generation']
            generations.append(gen_num)

            # Extract fitness values for this generation
            gen_fitness_vals = list(gen_data.get('population_fitness', []))
            fitnesses.extend(gen_fitness_vals)

            # Sort all accumulated fitnesses and take top 10 (like original code)
            fitnesses_sorted = sorted(fitnesses, reverse=True)
            population = fitnesses_sorted[:10]  # Top 10 fitnesses

            if population:
                best_fitness = population[0]
                mean_fitness = np.mean(population)
            else:
                best_fitness = 0
                mean_fitness = 0

            designs_trained = gen_data.get('total_designs_trained', 0)

            # Store for plotting
            mean_fitnesses.append(mean_fitness)
            best_fitnesses.append(best_fitness)
            designs_trained_cum.append(designs_trained)

        except Exception as e:
            print(f"Error processing {gen_file}: {e}")
            continue

    return generations, mean_fitnesses, best_fitnesses, designs_trained_cum

def save_comparison_results(surrogate_results, baseline_results, base_experiment_id):
    """Save raw comparison results"""

    # Create comparison directory
    comparison_dir = f"Experiments/Comparisons/{base_experiment_id}"
    os.makedirs(comparison_dir, exist_ok=True)

    # Simple data structure with raw results
    comparison_data = {
        'metadata': {
            'base_experiment_id': base_experiment_id,
            'timestamp': datetime.now().isoformat(),
            'n_runs': len(surrogate_results),
            'method': 'CMA-ES'
        },
        'surrogate_results': surrogate_results,
        'baseline_results': baseline_results,
        'experimental_parameters': {
            'initial_samples': INITIAL_SAMPLES,
            'cmaes_population_size': CMAES_POPULATION_SIZE_BASE,
            'cmaes_sigma': CMAES_SIGMA,
            'num_generations': NUM_GENERATIONS,
            'max_policies_per_generation': MAX_POLICIES_PER_GENERATION,
            'min_predicted_fitness': MIN_PREDICTED_FITNESS,
            'design_bounds': BOUNDS
        }
    }

    # Save as pickle for exact reproduction
    pickle_path = f"{comparison_dir}/comparison_results.pkl"
    with open(pickle_path, 'wb') as f:
        pickle.dump(comparison_data, f)

    json_data = convert_numpy_types(comparison_data)

    # Save as JSON for easy reading
    json_path = f"{comparison_dir}/comparison_results.json"
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)

    print(f"💾 Comparison results saved to:")
    print(f"   📊 JSON: {json_path}")
    print(f"   🗄️  Pickle: {pickle_path}")

def create_comparison_plots(surrogate_results, baseline_results, base_experiment_id):
    """Create comparison visualization with clear legends and labels"""

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Plot 1: Final Fitness Comparison
    methods = ['Surrogate', 'Baseline']
    fitness_means = [
        np.mean([r['final_fitness'] for r in surrogate_results]),
        np.mean([r['final_fitness'] for r in baseline_results])
    ]
    fitness_stds = [
        np.std([r['final_fitness'] for r in surrogate_results]),
        np.std([r['final_fitness'] for r in baseline_results])
    ]

    # Bar plot with labels
    bars1 = axes[0].bar(methods, fitness_means, yerr=fitness_stds, capsize=5,
                        color=['#1f77b4', '#ff7f0e'], alpha=0.7,
                        label='Mean ± Std')

    # Add value labels on bars
    for i, (mean, std) in enumerate(zip(fitness_means, fitness_stds)):
        axes[0].text(i, mean + std + max(fitness_means) * 0.02,
                     f'{mean:.1f}±{std:.1f}',
                     ha='center', va='bottom', fontweight='bold')

    axes[0].set_ylabel('Final Fitness Score')
    axes[0].set_title('CMA-ES Final Fitness Comparison\n(Higher is Better)')
    axes[0].grid(True, alpha=0.3)

    # Add individual run points with legend
    surrogate_fitness = [r['final_fitness'] for r in surrogate_results]
    baseline_fitness = [r['final_fitness'] for r in baseline_results]

    scatter1 = axes[0].scatter([0] * len(surrogate_fitness), surrogate_fitness,
                               color='darkblue', alpha=0.8, s=60,
                               label='Individual Runs', marker='o', edgecolor='white', linewidth=1)
    axes[0].scatter([1] * len(baseline_fitness), baseline_fitness,
                    color='darkorange', alpha=0.8, s=60,
                    marker='o', edgecolor='white', linewidth=1)

    # Add legend for first plot
    axes[0].legend(loc='upper right')

    # Plot 2: Sample Efficiency
    surrogate_efficiency = [r['final_fitness'] / r['designs_trained'] for r in surrogate_results]
    baseline_efficiency = [r['final_fitness'] / r['designs_trained'] for r in baseline_results]

    efficiency_means = [np.mean(surrogate_efficiency), np.mean(baseline_efficiency)]
    efficiency_stds = [np.std(surrogate_efficiency), np.std(baseline_efficiency)]

    bars2 = axes[1].bar(methods, efficiency_means, yerr=efficiency_stds, capsize=5,
                        color=['#1f77b4', '#ff7f0e'], alpha=0.7,
                        label='Mean ± Std')

    # Add value labels on bars
    for i, (mean, std) in enumerate(zip(efficiency_means, efficiency_stds)):
        axes[1].text(i, mean + std + max(efficiency_means) * 0.02,
                     f'{mean:.2f}±{std:.2f}',
                     ha='center', va='bottom', fontweight='bold')

    axes[1].set_ylabel('Fitness Score per Design Trained')
    axes[1].set_title('CMA-ES Sample Efficiency Comparison\n(Higher is Better)')
    axes[1].grid(True, alpha=0.3)

    # Add individual efficiency points
    axes[1].scatter([0] * len(surrogate_efficiency), surrogate_efficiency,
                    color='darkblue', alpha=0.8, s=60,
                    label='Individual Runs', marker='o', edgecolor='white', linewidth=1)
    axes[1].scatter([1] * len(baseline_efficiency), baseline_efficiency,
                    color='darkorange', alpha=0.8, s=60,
                    marker='o', edgecolor='white', linewidth=1)

    # Add legend for second plot
    axes[1].legend(loc='upper right')

    # Add overall figure title
    fig.suptitle(f'CMA-ES Method Comparison Results: {base_experiment_id}',
                 fontsize=16, fontweight='bold', y=0.98)

    # Add method color legend at figure level
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#1f77b4', alpha=0.7, label='Surrogate Method'),
        Patch(facecolor='#ff7f0e', alpha=0.7, label='Baseline Method')
    ]
    fig.legend(handles=legend_elements, loc='upper center',
               bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=True)

    plt.tight_layout()
    plt.subplots_adjust(top=0.9, bottom=0.1)

    # Save plot
    plot_path = f"Experiments/Comparisons/{base_experiment_id}/plots.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📈 Comparison plot saved to: {plot_path}")
    plt.show()

def get_next_experiment_id():
    """Get the next experiment ID"""
    if not os.path.exists("Experiments"):
        os.makedirs("Experiments")
        return 1

    existing_ids = [int(f) for f in os.listdir("Experiments") if f.isdigit()]
    return max(existing_ids, default=0) + 1

def get_next_comparison_experiment_id():
    """Get the next experiment ID"""
    if not os.path.exists("Experiments/Comparisons"):
        os.makedirs("Experiments/Comparisons")
        return 1

    existing_ids = [int(f) for f in os.listdir("Experiments/Comparisons") if f.isdigit()]
    return max(existing_ids, default=0) + 1

def get_next_baseline_experiment_id():
    """Get the next experiment ID"""
    if not os.path.exists("Experiments/Baseline"):
        os.makedirs("Experiments/Baseline")
        return 1

    existing_ids = [int(f) for f in os.listdir("Experiments/Baseline") if f.isdigit()]
    return max(existing_ids, default=0) + 1

def set_all_seeds(seed):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def convert_numpy_types(obj):
    """Recursively convert NumPy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

class ExplorationAnalysis:
    """
    Simplified exploration analysis focusing on the 3 most important metrics
    for sparse sampling in high-dimensional spaces
    """

    def __init__(self):
        self.bounds_dict = BOUNDS
        self.dimension_names = list(self.bounds_dict.keys())
        self.bounds = np.array([self.bounds_dict[key] for key in self.dimension_names])

    def normalize_designs(self, designs):
        """Normalize designs to [0,1] hypercube"""
        return (designs - self.bounds[:, 0]) / (self.bounds[:, 1] - self.bounds[:, 0])

    def calculate_three_key_metrics(self, designs):
        """
        Calculate the 3 most important metrics for sparse high-D sampling:
        1. Diversity Index - How spread out are the designs
        2. Space Utilization - How much of each dimension's range is used
        3. Uniformity Score - How evenly distributed are the designs
        """
        if len(designs) < 2:
            return {'diversity_index': 0, 'space_utilization': 0, 'uniformity_score': 0}

        designs_norm = self.normalize_designs(designs)

        # 1. DIVERSITY INDEX - Overall spread relative to maximum possible
        distances = pdist(designs_norm)
        theoretical_max = np.sqrt(len(self.bounds))  # Diagonal of unit hypercube (furthest possible distance between two points)
        diversity_index = np.mean(distances) / theoretical_max

        # 2. SPACE UTILIZATION - How much of the design space range is used
        ranges = np.max(designs_norm, axis=0) - np.min(designs_norm, axis=0)
        space_utilization = np.mean(ranges)  # Average across all dimensions

        # 3. UNIFORMITY SCORE - How evenly distributed (vs clustered)
        k = min(3, len(designs_norm) - 1)
        nbrs = NearestNeighbors(n_neighbors=k + 1).fit(designs_norm)
        nn_distances, _ = nbrs.kneighbors(designs_norm)
        nn_distances = nn_distances[:, 1:]  # Exclude self-distances

        # Higher uniformity = lower coefficient of variation in NN distances
        mean_nn = np.mean(nn_distances)
        std_nn = np.std(nn_distances)
        uniformity_score = 1.0 / (1.0 + std_nn / (mean_nn + 1e-10))

        return {
            'diversity_index': diversity_index,
            'space_utilization': space_utilization,
            'uniformity_score': uniformity_score
        }

    def load_and_analyze(self, base_experiment_id, n_runs=3):
        """Load data and calculate metrics for all runs"""

        surrogate_metrics = []
        baseline_metrics = []
        random_metrics = []
        random_uniform_metrics = []

        print(f"Analyzing {n_runs} runs...")

        for run in range(n_runs):
            surrogate_exp_id = f"{base_experiment_id}/surrogate_run{run}"
            baseline_exp_id = f"{base_experiment_id}/baseline_run{run}"
            random_exp_id = f"{base_experiment_id}/random_run{run}"
            random_uniform_exp_id = f"{base_experiment_id}/random_uniform_run{run}"

            surrogate_path = f"Experiments/{surrogate_exp_id}/evolution_data/final_results.pkl"
            baseline_path = f"Experiments/{baseline_exp_id}/evolution_data/final_results.pkl"
            random_path = f"Experiments/{random_exp_id}/results.pkl"
            random_uniform_path = f"Experiments/{random_uniform_exp_id}/results.pkl"

            # Load surrogate data
            if os.path.exists(surrogate_path):
                try:
                    with open(surrogate_path, 'rb') as f:
                        surrogate_results = pickle.load(f)
                    surrogate_designs = np.array(
                        [list(design) for design in surrogate_results['trained_designs'].keys()])

                    metrics = self.calculate_three_key_metrics(surrogate_designs)
                    metrics['n_designs'] = len(surrogate_designs)
                    metrics['run'] = run
                    surrogate_metrics.append(metrics)

                    print(f"✓ Run {run}: {len(surrogate_designs)} surrogate designs")

                except Exception as e:
                    print(f"✗ Run {run}: Error loading surrogate data - {e}")

            # Load baseline data
            if os.path.exists(baseline_path):
                try:
                    with open(baseline_path, 'rb') as f:
                        baseline_results = pickle.load(f)
                    baseline_designs = np.array([list(design) for design in baseline_results['trained_designs'].keys()])

                    metrics = self.calculate_three_key_metrics(baseline_designs)
                    metrics['n_designs'] = len(baseline_designs)
                    metrics['run'] = run
                    baseline_metrics.append(metrics)

                    print(f"✓ Run {run}: {len(baseline_designs)} baseline designs")

                except Exception as e:
                    print(f"✗ Run {run}: Error loading baseline data - {e}")

            # Load random data
            if os.path.exists(random_path):
                try:
                    with open(random_path, 'rb') as f:
                        results = pickle.load(f)

                    designs = results[100]['designs']
                    designs = np.array([list(design) for design in designs])
                    metrics = self.calculate_three_key_metrics(designs)
                    metrics['n_designs'] = len(designs)
                    metrics['run'] = run
                    random_metrics.append(metrics)

                    print(f"✓ Run {run}: {len(designs)} random designs")

                except Exception as e:
                    print(f"✗ Run {run}: Error loading random data - {e}")

            if os.path.exists(random_uniform_path):
                try:
                    with open(random_uniform_path, 'rb') as f:
                        results = pickle.load(f)

                    designs = results[100]['designs']
                    designs = np.array([list(design) for design in designs])
                    metrics = self.calculate_three_key_metrics(designs)
                    metrics['n_designs'] = len(designs)
                    metrics['run'] = run
                    random_uniform_metrics.append(metrics)

                    print(f"✓ Run {run}: {len(designs)} random uniform designs")

                except Exception as e:
                    print(f"✗ Run {run}: Error loading random uniform data - {e}")


        return surrogate_metrics, baseline_metrics, random_metrics, random_uniform_metrics

    def create_simple_comparison(self, surrogate_metrics, baseline_metrics, random_metrics, random_uniform_metrics):
        """Create clean, focused comparison"""

        if not surrogate_metrics or not baseline_metrics:
            print("No data to analyze!")
            return None, None

        # Extract values for each metric
        metrics_names = ['diversity_index', 'space_utilization', 'uniformity_score']
        metrics_labels = ['Diversity Index\n(Higher = More Spread)',
                          'Space Utilization\n(Higher = More Coverage)',
                          'Uniformity Score\n(Higher = Less Clustering)']

        surrogate_values = {metric: [run[metric] for run in surrogate_metrics] for metric in metrics_names}
        baseline_values = {metric: [run[metric] for run in baseline_metrics] for metric in metrics_names}
        random_values = {metric: [run[metric] for run in random_metrics] for metric in metrics_names}
        random_uniform_values = {metric: [run[metric] for run in random_uniform_metrics] for metric in metrics_names}

        # Calculate stats
        stats_data = []
        for i, metric in enumerate(metrics_names):
            surr_mean = np.mean(surrogate_values[metric])
            surr_std = np.std(surrogate_values[metric])
            base_mean = np.mean(baseline_values[metric])
            base_std = np.std(baseline_values[metric])
            rand_mean = np.mean(random_values[metric])
            rand_std = np.std(random_values[metric])
            rand_uniform_mean = np.mean(random_uniform_values[metric])
            rand_uniform_std = np.std(random_uniform_values[metric])

            # Statistical significance
            t_stat, p_val = stats.ttest_ind(surrogate_values[metric], baseline_values[metric])
            significance = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""

            stats_data.append({
                'metric': metrics_labels[i],
                'surrogate_mean': surr_mean,
                'surrogate_std': surr_std,
                'baseline_mean': base_mean,
                'baseline_std': base_std,
                'random_mean': rand_mean,
                'random_std': rand_std,
                'random_uniform_mean': rand_uniform_mean,
                'random_uniform_std': rand_uniform_std,
                'p_value': p_val,
                'significance': significance,
                'winner': 'Surrogate' if surr_mean > base_mean else 'Baseline',
                'advantage': abs(surr_mean - base_mean) / max(surr_mean, base_mean) * 100
            })

        return stats_data, (surrogate_values, baseline_values, random_values)

    def plot_simple_comparison(self, stats_data, raw_values, experiment_id):
        """Create clean, focused visualization"""

        fig, (ax1) = plt.subplots(1, 1, figsize=(12, 6))

        # Left plot: Bar chart with error bars
        metrics = [s['metric'] for s in stats_data]
        surrogate_means = [s['surrogate_mean'] for s in stats_data]
        surrogate_stds = [s['surrogate_std'] for s in stats_data]
        baseline_means = [s['baseline_mean'] for s in stats_data]
        baseline_stds = [s['baseline_std'] for s in stats_data]
        random_means = [s['random_mean'] for s in stats_data]
        random_stds = [s['random_std'] for s in stats_data]
        random_uniform_means = [s['random_uniform_mean'] for s in stats_data]
        random_uniform_stds = [s['random_uniform_std'] for s in stats_data]

        x = np.arange(len(metrics))
        width = 0.2  # Reduced width to accommodate 4 bars

        # Position bars with equal spacing
        ax1.bar(x - 1.5 * width, surrogate_means, width, yerr=surrogate_stds,
                label='Surrogate', color='#2E86C1', alpha=0.8, capsize=5)
        ax1.bar(x - 0.5 * width, baseline_means, width, yerr=baseline_stds,
                label='Baseline', color='#E74C3C', alpha=0.8, capsize=5)
        ax1.bar(x + 0.5 * width, random_means, width, yerr=random_stds,
                label='Random Cluster Centroids', color='#95A5A6', alpha=0.8, capsize=5)
        ax1.bar(x + 1.5 * width, random_uniform_means, width, yerr=random_uniform_stds,
                label='Random Uniform', color='#F39C12', alpha=0.8, capsize=5)

        # Add green reference lines for each metric
        reference_values = [0.4, 0.6, 0.6]  # One value per metric

        for i, ref_val in enumerate(reference_values[:len(metrics)]):
            # Draw horizontal line spanning the width of each metric's bars
            line_start = i - 1.5 * width
            line_end = i + 1.5 * width
            # Add label only for the first line to appear once in legend
            label = 'Good Score Threshold' if i == 0 else None
            ax1.plot([line_start, line_end], [ref_val, ref_val],
                     color='green', linewidth=2, alpha=0.7, label=label)

        # Add significance stars
        for i, stat in enumerate(stats_data):
            if stat['significance']:
                max_val = max(stat['surrogate_mean'] + stat['surrogate_std'],
                              stat['baseline_mean'] + stat['baseline_std'],
                              stat['random_mean'] + stat['random_std'],
                              stat['random_uniform_mean'] + stat['random_uniform_std'])
                ax1.text(i, max_val + 0.02, stat['significance'],
                         ha='center', va='bottom', fontsize=16, fontweight='bold')

        ax1.set_ylabel('Score', fontsize=12)
        ax1.set_title('CMA-ES Key Exploration Metrics (100 Designs in 15D Space) \n Averaged over 9 Seeds', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics, fontsize=12)
        ax1.legend(fontsize=12)
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim(0, 1.2)

        # Add significance legend in top left
        significance_text = "Significance:\n*** p < 0.001\n** p < 0.01\n* p < 0.05"
        ax1.text(0.02, 0.6, significance_text, transform=ax1.transAxes,
                 fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

        plt.tight_layout()

        # Save plot
        os.makedirs(f"Experiments/{experiment_id}", exist_ok=True)
        plot_path = f"Experiments/{experiment_id}/exploration_analysis.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')

        plt.show()
        return

    def print_simple_summary(self, stats_data):
        """Print clean, actionable summary"""

        print("\n" + "=" * 60)
        print("EXPLORATION EFFICIENCY: SURROGATE vs BASELINE")
        print("=" * 60)
        print("Context: 100 designs in 15D space (extremely sparse sampling)")
        print("Question: Which method uses these 100 evaluations more effectively?")
        print()

        # Create summary table
        df_data = []
        for stat in stats_data:
            df_data.append([
                stat['metric'].split('\n')[0],
                f"{stat['surrogate_mean']:.3f} ± {stat['surrogate_std']:.3f}",
                f"{stat['baseline_mean']:.3f} ± {stat['baseline_std']:.3f}",
                stat['winner'],
                f"{stat['advantage']:.1f}%" + (" " + stat['significance'] if stat['significance'] else "")
            ])

        df = pd.DataFrame(df_data, columns=[
            'Metric', 'Surrogate', 'Baseline', 'Winner', 'Advantage'
        ])

        print(df.to_string(index=False))
        print("\nSignificance: *** p<0.001, ** p<0.01, * p<0.05")

        # Overall winner
        surrogate_wins = sum(1 for s in stats_data if s['winner'] == 'Surrogate')
        baseline_wins = sum(1 for s in stats_data if s['winner'] == 'Baseline')

        print(f"\n🏆 VERDICT:")
        if surrogate_wins > baseline_wins:
            print(f"SURROGATE METHOD wins {surrogate_wins}/3 key metrics")
            print("→ Makes better use of limited design evaluations")
        elif baseline_wins > surrogate_wins:
            print(f"BASELINE METHOD wins {baseline_wins}/3 key metrics")
            print("→ Makes better use of limited design evaluations")
        else:
            print("TIE - Both methods perform similarly")

        # Practical interpretation
        print(f"\n📊 PRACTICAL MEANING:")
        print("• Diversity: How different are your 100 designs from each other?")
        print("• Space Utilization: How much of each parameter's range did you explore?")
        print("• Uniformity: Are designs evenly spread or clustered together?")
        print()
        print("In sparse sampling, these matter more than absolute coverage!")


if __name__ == "__main__":
    print('Run from main.py')
