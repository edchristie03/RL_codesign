import sys
import os

# Add project root to path (assuming script is in a subdirectory)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
sys.path.insert(0, project_root)

from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pymunk_experiments_tunnel.gripper2.discrete_control.RL.environment import Environment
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

warnings.filterwarnings('ignore')

shape_name, vertex = "Equi Triangle", [(-30, -30), (30, -30), (0, 30)] #"Square", [(-30, -30), (30, -30), (30, 30), (-30, 30)]

# CMA-ES Co-Design Parameters
INITIAL_SAMPLES = 10  # Initial random samples to bootstrap surrogate
NUM_GENERATIONS = 10
UCB_KAPPA = 2.0

# CMA-ES specific parameters (configurable)
CMAES_POPULATION_SIZE = 10  # Configurable - default based on 4 + 3*ln(n) for n=5
CMAES_SIGMA = 50.0  # Initial step size (configurable)
CMAES_BOUNDS_WEIGHT = 1e3  # Weight for bounds penalty (configurable)

# Surrogate filtering thresholds
MIN_PREDICTED_FITNESS = -25000  # Don't train policies below this predicted fitness
MAX_POLICIES_PER_GENERATION = 10  # Limit expensive training (configurable)

# Neural Network Parameters (configurable)
NN_HIDDEN_SIZES = [256, 128, 64]
NN_LEARNING_RATE = 1e-3
NN_BATCH_SIZE = 4
NN_EPOCHS = 500
NN_DROPOUT = 0.2
NN_ENSEMBLE_SIZE = 5

# Design vector bounds
BOUNDS = {
    'base_width': (50, 300),
    'left_finger_1': (30, 200),
    'right_finger_1': (30, 100),
    'left_finger_2': (30, 200),
    'right_finger_2': (30, 100)
}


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
    """CMA-ES implementation for design optimization"""

    def __init__(self, dimension, bounds, population_size=None, sigma=None):
        self.dimension = dimension
        self.bounds = np.array(list(bounds.values()))
        self.lower_bounds = self.bounds[:, 0]
        self.upper_bounds = self.bounds[:, 1]

        # CMA-ES parameters (configurable)
        self.population_size = population_size or (4 + int(3 * np.log(dimension)))
        self.mu = self.population_size // 2  # Number of parents
        self.sigma = sigma or np.mean(self.upper_bounds - self.lower_bounds) / 6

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

        # Extract finger lengths
        lf1, rf1, lf2, rf2 = clipped[1], clipped[2], clipped[3], clipped[4]

        # Enforce asymmetry: left_total >= right_total
        left_total = lf1 + lf2
        right_total = rf1 + rf2

        if left_total < right_total:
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

        # Update evolution paths
        y = (self.mean - old_mean) / self.sigma
        z = self.invsqrtC @ y

        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mu_eff) * z
        hsig = (np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.generation + 1))
                < 1.4 + 2 / (self.dimension + 1))

        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mu_eff) * y

        # Update covariance matrix
        artmp = (sorted_solutions[:self.mu] - old_mean) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C +
                  self.c1 * (self.pc[:, np.newaxis] @ self.pc[np.newaxis, :] +
                             (1 - hsig) * self.cc * (2 - self.cc) * self.C) +
                  self.cmu * artmp.T @ np.diag(self.weights) @ artmp)

        # Update step size
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1))

        self.generation += 1

    def get_mean(self):
        """Get current distribution mean"""
        return self.mean.copy()


class CMAESCoDesign:
    """CMA-ES based co-design with surrogate model"""

    def __init__(self, experiment_id):
        self.experiment_id = experiment_id
        self.nn_model = None
        self.trained_designs = {}  # {design: {'fitness': float, 'model_path': str, 'generation': int}}
        self.surrogate_data = []  # [(design, fitness)] - only for designs we actually trained

        # Initialize CMA-ES
        self.cmaes = CMAESOptimizer(
            dimension=5,
            bounds=BOUNDS,
            population_size=CMAES_POPULATION_SIZE,
            sigma=CMAES_SIGMA
        )

        self.global_best_design = None
        self.global_best_fitness = float('-inf')
        self.global_best_generation = 0

        # Track generation data
        self.generation_data = []  # Store mean, best fitness, etc. for each generation
        self.surrogate_stats = {}

        self.save_experiment_config(experiment_id)

    def design_tuple_to_array(self, design_tuple):
        """Convert design tuple to numpy array"""
        return np.array(list(design_tuple))

    def design_array_to_tuple(self, design_array):
        """Convert design array to tuple (rounded for consistency)"""
        return tuple(round(x, 0) for x in design_array)

    def train_and_evaluate_design(self, design_vector, generation):
        """Train a policy for a design and evaluate it"""
        print(f"🔧 Training policy for design: {tuple(int(x) for x in design_vector)}")

        N_ENVS = 8
        policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

        def make_env(vertex, rank, design_vector, render=False):
            def _init():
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

        best_ckpt = SaveBestWithStats(
            eval_env_fast,
            vecnormalize=train_env,
            experiment_id=self.experiment_id,
            design_id=design_id,
            generation=generation,
            best_model_save_path=models_dir,
            n_eval_episodes=10,
            eval_freq=10000,
            deterministic=True,
            render=False,
            verbose=0,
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

        model.learn(total_timesteps=1500000, callback=[best_ckpt])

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
            input_dim=5,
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
            should_train = (trained_count < MAX_POLICIES_PER_GENERATION and
                            pred >= MIN_PREDICTED_FITNESS)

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
                # Use surrogate prediction
                fitness_values[idx] = pred
                if trained_count >= MAX_POLICIES_PER_GENERATION:
                    reason = "budget exhausted"
                else:
                    reason = f"below threshold ({pred:.1f} < {MIN_PREDICTED_FITNESS})"
                print(f"📊 Surrogate: {candidate} -> {pred:.1f} ({reason})")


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

        def convert_to_json_serializable(obj):
            """Convert numpy types to native Python types"""
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, list):
                return [convert_to_json_serializable(item) for item in obj]
            elif isinstance(obj, tuple):
                return [convert_to_json_serializable(item) for item in obj]
            else:
                return obj

        # Convert to JSON-serializable format
        stats_to_save = {}
        for generation, gen_data in self.surrogate_stats.items():
            stats_to_save[str(generation)] = {
                key: convert_to_json_serializable(values)
                for key, values in gen_data.items()
            }

        os.makedirs(f"Experiments/{self.experiment_id}/Surrogate_Data", exist_ok=True)
        filepath = f"Experiments/{self.experiment_id}/Surrogate_Data/surrogate_predictions.json"

        with open(filepath, 'w') as f:
            json.dump(stats_to_save, f, indent=2)

    def save_experiment_config(self, experiment_id, additional_params=None):
        """
        Save all experiment configuration parameters to a JSON file

        Args:
            experiment_id: Experiment ID for saving
            additional_params: Optional dictionary of additional parameters to save
        """

        # Collect all configuration parameters
        config = {
            # CMA-ES Co-Design Parameters
            'INITIAL_SAMPLES': INITIAL_SAMPLES,
            'NUM_GENERATIONS': NUM_GENERATIONS,
            'UCB_KAPPA': UCB_KAPPA,

            # CMA-ES specific parameters
            'CMAES_POPULATION_SIZE': CMAES_POPULATION_SIZE,
            'CMAES_SIGMA': CMAES_SIGMA,
            'CMAES_BOUNDS_WEIGHT': CMAES_BOUNDS_WEIGHT,

            # Surrogate filtering thresholds
            'MIN_PREDICTED_FITNESS': MIN_PREDICTED_FITNESS,
            'MAX_POLICIES_PER_GENERATION': MAX_POLICIES_PER_GENERATION,

            # Neural Network Parameters
            'NN_HIDDEN_SIZES': NN_HIDDEN_SIZES,
            'NN_LEARNING_RATE': NN_LEARNING_RATE,
            'NN_BATCH_SIZE': NN_BATCH_SIZE,
            'NN_EPOCHS': NN_EPOCHS,
            'NN_DROPOUT': NN_DROPOUT,
            'NN_ENSEMBLE_SIZE': NN_ENSEMBLE_SIZE,

            # Design vector bounds
            'BOUNDS': BOUNDS,

            # Metadata
            'experiment_id': experiment_id,
            'timestamp': datetime.now().isoformat(),
            'config_version': '10.0'
        }

        # Add any additional parameters
        if additional_params:
            config.update(additional_params)

        # Create directory if it doesn't exist
        config_dir = f"Experiments/{experiment_id}/config"
        os.makedirs(config_dir, exist_ok=True)

        # Save to JSON file
        config_path = f"{config_dir}/experiment_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4, sort_keys=True)

        print(f"✅ Configuration saved to: {config_path}")
        return config_path

    def run_optimization(self):
        """Run CMA-ES co-design optimization"""
        print("=== CMA-ES CO-DESIGN OPTIMIZATION ===")
        print(f"Population size: {CMAES_POPULATION_SIZE}")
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

        trained_indicies = []
        # Train initial designs
        for i, design in enumerate(initial_designs):
            print(f"Training initial design {i + 1}/{len(initial_designs)}")
            self.train_and_evaluate_design(design, generation=0)
            trained_indicies.append(i)

        # Fit initial surrogate
        self.fit_surrogate()

        # Save initial generation data
        initial_population_fitness = [fitness for _, fitness in self.surrogate_data]
        self.save_generation_data(0, self.cmaes.get_mean(), initial_population_fitness, trained_indicies)

        # Main CMA-ES optimization loop
        for generation in range(1, NUM_GENERATIONS + 1):
            print(f"\n{'=' * 60}")
            print(f"GENERATION {generation}/{NUM_GENERATIONS}")
            print('=' * 60)
            print(f"CMA-ES mean: {tuple(int(x) for x in self.cmaes.get_mean())}")
            print(f"CMA-ES sigma: {self.cmaes.sigma:.2f}")

            # Generate candidates from CMA-ES
            candidate_arrays = self.cmaes.ask()

            # Add the mean as the first solution
            mean_solution = np.round(self.cmaes.get_mean()).astype(int)
            mean_solution = self.cmaes.clip_to_bounds(mean_solution)

            # Process all solutions (including replacing first with mean)
            processed_arrays = []
            for i, arr in enumerate(candidate_arrays):
                if i == 0:
                    # Replace first solution with mean
                    processed_arrays.append(mean_solution)
                else:
                    # Process other solutions
                    processed = np.round(arr).astype(int)
                    processed = self.cmaes.clip_to_bounds(processed)
                    processed_arrays.append(processed)

            # Convert all to tuples at the end
            candidates = [self.design_array_to_tuple(arr) for arr in processed_arrays]

            print(f"Generation {generation} solutions:")
            for i, sol in enumerate(candidates):
                if i == 0:
                    print(f"{sol} (mean)")
                else:
                    print(sol)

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

            # Refit surrogate with new training data
            if len(self.surrogate_data) >= 5:
                self.fit_surrogate()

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
            print(f"  CMA-ES sigma: {self.cmaes.sigma:.2f}")

            # Update CMA-ES with fitness values
            self.cmaes.tell(candidate_arrays, fitness_values)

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
                'cmaes_population_size': CMAES_POPULATION_SIZE,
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
        for ep in range(5):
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

    except FileNotFoundError:
        print("No results found. Run optimization first.")

def analyze_results(experiment_id):
    """Analyze CMA-ES optimization results"""
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
            results = pickle.load(f)

        print("\n=== CMA-ES Co-Design Results ===")
        print(f"Best design: {tuple(int(x) for x in results['best_design'])}")
        print(f"Best fitness: {results['best_fitness']:.2f}")
        print(f"Found in generation: {results['best_generation']}")
        print(f"Total designs trained: {results['total_designs_trained']}")
        print(f"Final mean design: {tuple(int(x) for x in results.get('final_mean_design', 'N/A'))}")
        print(f"Final sigma: {results.get('final_sigma', 'N/A')}")

        # Print all trained designs
        print(f"\nAll Trained Designs:")
        trained_designs = [(design, info['fitness'], info['generation']) for design, info in
                           results['trained_designs'].items()]
        trained_designs.sort(key=lambda x: x[1], reverse=True)

        for i, (design, fitness, gen) in enumerate(trained_designs):
            print(f"  {i + 1}. {tuple(int(x) for x in design)} | Fitness: {fitness:.2f} | Gen: {gen}")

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
            sigmas = []
            mean_designs = []

            for gen_file in generation_files[1:]:
                with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                    gen_data = pickle.load(f)

                gen_num = gen_data['generation']
                generations.append(gen_num)

                mean_design = gen_data.get('mean_design', [0] * 5)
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
                sigmas.append(sigma)
                mean_designs.append(mean_design)

                # Format mean design for display
                mean_design_str = f"[{', '.join(f'{x:.0f}' for x in mean_design)}]"

                print(f"{gen_num:3d} | {mean_design_str:11s} | {best_fitness:8.1f} | {mean_fitness:8.1f} | "
                      f"{std_fitness:7.1f} | {sigma:5.1f} | {trained_this_gen:7d} | {total_trained:13d}")

            # Create comprehensive plots
            if generations:
                fig, axes = plt.subplots(2, 3, figsize=(18, 12))
                fig.suptitle(f'CMA-ES Co-Design Analysis - Experiment {experiment_id}', fontsize=16)

                # Plot 10: Fitness evolution
                ax1 = axes[0, 0]
                ax1.errorbar(generations, mean_fitnesses, yerr=std_fitnesses,
                             label='Mean ± Std', marker='o', capsize=5, color='blue')
                ax1.plot(generations, best_fitnesses, 'r-', marker='s',
                         label='Best', linewidth=2)
                ax1.set_xlabel('Generation')
                ax1.set_ylabel('Fitness')
                ax1.set_title('Fitness Evolution')
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # Plot 2: Cumulative designs trained
                ax2 = axes[0, 1]
                ax2.plot(generations, designs_trained_cum, 'g-', marker='^', linewidth=2)
                ax2.set_xlabel('Generation')
                ax2.set_ylabel('Cumulative Designs Trained')
                ax2.set_title('Training Progress')
                ax2.grid(True, alpha=0.3)

                # Plot 3: CMA-ES sigma evolution
                ax3 = axes[0, 2]
                ax3.plot(generations, sigmas, 'm-', marker='d', linewidth=2)
                ax3.set_xlabel('Generation')
                ax3.set_ylabel('Sigma')
                ax3.set_title('CMA-ES Step Size Evolution')
                ax3.grid(True, alpha=0.3)

                # Plot 4-6: Mean design parameter evolution
                param_names = ['base_width', 'left_finger_1', 'right_finger_1', 'left_finger_2', 'right_finger_2']
                colors = ['red', 'blue', 'green', 'orange', 'purple']

                ax4 = axes[1, 0]
                for i in range(5):
                    param_values = [design[i] for design in mean_designs]
                    ax4.plot(generations, param_values, color=colors[i], marker='o',
                             label=param_names[i], linewidth=2)
                ax4.set_xlabel('Generation')
                ax4.set_ylabel('Parameter Value')
                ax4.set_title('Mean Design Evolution')
                ax4.legend()
                ax4.grid(True, alpha=0.3)

                # Plot 5: Fitness vs generation scatter
                ax5 = axes[1, 1]
                ax5.scatter(generations, best_fitnesses, c=sigmas, cmap='viridis', s=100)
                colorbar = plt.colorbar(ax5.collections[0], ax=ax5)
                colorbar.set_label('Sigma')
                ax5.set_xlabel('Generation')
                ax5.set_ylabel('Best Fitness')
                ax5.set_title('Best Fitness vs Sigma')
                ax5.grid(True, alpha=0.3)

                # Plot 6: Parameter space visualization (first 2 dimensions)
                ax6 = axes[1, 2]
                param_0 = [design[0] for design in mean_designs]
                param_1 = [design[1] for design in mean_designs]
                scatter = ax6.scatter(param_0, param_1, c=generations, cmap='plasma', s=100)
                colorbar2 = plt.colorbar(scatter, ax=ax6)
                colorbar2.set_label('Generation')
                ax6.set_xlabel(param_names[0])
                ax6.set_ylabel(param_names[1])
                ax6.set_title('Mean Design Trajectory (2D)')
                ax6.grid(True, alpha=0.3)

                # Add arrows to show progression
                for i in range(len(param_0) - 1):
                    ax6.annotate('', xy=(param_0[i + 1], param_1[i + 1]), xytext=(param_0[i], param_1[i]),
                                 arrowprops=dict(arrowstyle='->', alpha=0.5, color='black'))

                plt.tight_layout()

                # Save plot
                plot_path = f"Experiments/{experiment_id}/cmaes_analysis.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"\nCMA-ES analysis plot saved to: {plot_path}")

                plt.show()

                plot_design_evolution(experiment_id=experiment_id, steps_before_screenshot=100, save_individual_frames=False)

    except FileNotFoundError:
        print("No results found. Run optimization first.")

def plot_design_evolution(experiment_id=None, steps_before_screenshot=100, save_individual_frames=True):
    """
    Visualize gripper design evolution by rendering mean design from each generation

    Args:
        experiment_id: Experiment ID to analyze (if None, uses latest)
        steps_before_screenshot: Number of environment steps before taking screenshot
        save_individual_frames: Whether to save individual frame images
    """
    import matplotlib.image as mpimg
    from PIL import Image
    import numpy as np
    import os
    import pickle

    # Get experiment ID if not provided
    if experiment_id is None:
        if not os.path.exists("Experiments"):
            print("No experiments found!")
            return
        existing_ids = [int(f) for f in os.listdir("Experiments") if f.isdigit()]
        if not existing_ids:
            print("No experiments found!")
            return
        experiment_id = max(existing_ids)

    print(f"Creating design evolution visualization for experiment {experiment_id}")

    # Load generation data
    evolution_dir = f"Experiments/{experiment_id}/evolution_data"
    if not os.path.exists(evolution_dir):
        print(f"No evolution data found for experiment {experiment_id}")
        return

    generation_files = [f for f in os.listdir(evolution_dir)
                        if f.startswith("generation_") and f.endswith(".pkl")]
    generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    if not generation_files:
        print("No generation files found!")
        return

    # Create output directory
    output_dir = f"Experiments/{experiment_id}/design_evolution"
    os.makedirs(output_dir, exist_ok=True)

    # Collect mean designs from each generation
    mean_designs = []
    generation_numbers = []

    for gen_file in generation_files[1:]:
        with open(f"{evolution_dir}/{gen_file}", 'rb') as f:
            gen_data = pickle.load(f)

        gen_num = gen_data['generation']
        mean_design = gen_data.get('mean_design', None)

        if mean_design is not None:
            generation_numbers.append(gen_num)
            mean_designs.append(tuple(int(x) for x in mean_design))

    if not mean_designs:
        print("No mean designs found in generation data!")
        return

    print(f"Found {len(mean_designs)} generations to visualize")

    # Create environments and capture screenshots
    screenshot_paths = []
    design_info = []

    for i, (gen_num, design) in enumerate(zip(generation_numbers, mean_designs)):
        print(f"Rendering generation {gen_num} ({i + 1}/{len(mean_designs)}): {design}")

        try:
            # Create environment with mean design (single environment, not vectorized)
            env = Environment(vertex, training=False, render_mode="rgb_array", design_vector=design)

            # Reset environment
            obs = env.reset()

            # Take a few steps to let the gripper settle/move
            for step in range(steps_before_screenshot):
                # Use random actions or zero actions to just let physics settle
                action = 4 if step % 4 == 0 else 12  # Example: alternating actions
                action = 5 if step % 4 == 1 else action  # Another example action
                action = 10 if step % 4 == 2 else action  # Another example action
                action = 11 if step % 4 == 3 else action  # Another example action

                # Handle both old (4 values) and new (5 values) gym API
                step_result = env.step(action)
                if len(step_result) == 5:
                    obs, reward, terminated, truncated, info = step_result
                    done = terminated or truncated
                else:
                    obs, reward, done, info = step_result

                if done:
                    obs = env.reset()

            # Capture screenshot
            frame = env.render()

            # Handle pygame Surface objects
            if str(type(frame)) == "<class 'pygame.surface.Surface'>":
                import pygame
                # Convert pygame Surface to numpy array
                frame_array = pygame.surfarray.array3d(frame)
                # Pygame uses (width, height, channels), matplotlib expects (height, width, channels)
                frame = np.transpose(frame_array, (1, 0, 2))
                # Pygame RGB might be BGR, so flip the color channels if needed
                frame = frame[:, :, ::-1]  # Convert BGR to RGB
            elif hasattr(frame, 'shape') and len(frame.shape) == 3:
                # Already a valid RGB array
                pass
            elif hasattr(frame, '__array__'):
                # Convert to numpy array if possible
                frame = np.array(frame)
            else:
                print(f"  Warning: render() returned {type(frame)}, could not convert")
                env.close()
                continue

            # Ensure frame is uint8 format for proper display
            if frame.dtype != np.uint8:
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = frame.astype(np.uint8)

            print(f"  Captured frame shape: {frame.shape}, dtype: {frame.dtype}")

            # Save individual frame if requested
            if save_individual_frames:
                frame_path = f"{output_dir}/generation_{gen_num:02d}_design.png"
                Image.fromarray(frame).save(frame_path)
                screenshot_paths.append(frame_path)
                print(f"  Saved frame: {frame_path}")
            else:
                screenshot_paths.append(frame)

            # Store design info for labeling
            design_info.append({
                'generation': gen_num,
                'design': design,
                'frame': frame
            })

            env.close()

        except Exception as e:
            import traceback
            print(f"  Error rendering generation {gen_num}: {e}")
            print(f"  Line: {traceback.format_exc().splitlines()[-2].strip()}")
            continue

    if not design_info:
        print("No screenshots captured successfully!")
        return

    # Create combined visualization
    print("Creating combined evolution plot...")

    # Calculate grid size for subplots
    n_designs = len(design_info)
    cols = min(4, n_designs)  # Max 4 columns
    rows = (n_designs + cols - 1) // cols  # Ceiling division

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    fig.suptitle(f'Gripper Design Evolution - Experiment {experiment_id}', fontsize=16)

    # Handle case where we only have one row or column - ensure axes is always 2D indexable
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])
    else:
        axes = np.array(axes)

    # Plot each design
    for i, info in enumerate(design_info):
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
            img = mpimg.imread(screenshot_paths[i])
            ax.imshow(img)
        else:
            ax.imshow(info['frame'])

        # Add title with generation and design parameters
        title = f"Gen {info['generation']}\n"
        title += f"[{', '.join(str(int(x)) for x in info['design'])}]"
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide extra subplots if any
    for i in range(n_designs, rows * cols):
        row = i // cols
        col = i % cols

        # Get the correct axis for hiding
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
    print(f"Combined evolution plot saved to: {combined_path}")

    plt.show()

    # Create GIF animation if we have multiple frames
    if len(design_info) > 1 and save_individual_frames:
        try:
            from PIL import Image

            print("Creating GIF animation...")

            # Load all frames
            frames = []
            for path in screenshot_paths:
                if os.path.exists(path):
                    img = Image.open(path)
                    # Add text overlay with generation info
                    from PIL import ImageDraw, ImageFont

                    draw = ImageDraw.Draw(img)
                    gen_idx = screenshot_paths.index(path)
                    gen_info = design_info[gen_idx]

                    # Try to use a decent font, fall back to default if not available
                    try:
                        font = ImageFont.truetype("arial.ttf", 20)
                    except:
                        font = ImageFont.load_default()

                    text = f"Generation {gen_info['generation']}: {gen_info['design']}"

                    # Add background rectangle for text
                    bbox = draw.textbbox((10, 10), text, font=font)
                    draw.rectangle([bbox[0] - 5, bbox[1] - 5, bbox[2] + 5, bbox[3] + 5], fill='white', outline='black')
                    draw.text((10, 10), text, fill='black', font=font)

                    frames.append(img)

            if frames:
                gif_path = f"{output_dir}/design_evolution.gif"
                frames[0].save(
                    gif_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=1000,  # 10 second per frame
                    loop=0
                )
                print(f"GIF animation saved to: {gif_path}")

        except ImportError:
            print("PIL not available for GIF creation")
        except Exception as e:
            print(f"Error creating GIF: {e}")

    # Print summary
    print(f"\nDesign Evolution Summary:")
    print(f"Generations visualized: {len(design_info)}")
    if design_info:
        initial_design = design_info[0]['design']
        final_design = design_info[-1]['design']
        print(f"Initial design (Gen {design_info[0]['generation']}): {initial_design}")
        print(f"Final design (Gen {design_info[-1]['generation']}): {final_design}")

        # Calculate parameter changes
        print("\nParameter Evolution:")
        param_names = ['base_width', 'left_finger_1', 'right_finger_1', 'left_finger_2', 'right_finger_2']
        for i, param_name in enumerate(param_names):
            initial_val = initial_design[i]
            final_val = final_design[i]
            change = final_val - initial_val
            print(f"  {param_name}: {initial_val} → {final_val} (Δ{change:+.0f})")

    return design_info

def analyze_surrogate_predictions(experiment_id):
    """Analyze surrogate prediction accuracy over generations"""
    try:
        filepath = f"Experiments/{experiment_id}/Surrogate_Data/surrogate_predictions.json"

        with open(filepath, 'r') as f:
            stats = json.load(f)

        print("🔍 SURROGATE PREDICTION ACCURACY ANALYSIS")
        print("=" * 60)

        # Convert string keys back to integers
        generations = sorted([int(gen) for gen in stats.keys() if gen != '0'])

        if not generations:
            print("No prediction data found (surrogate predictions start from generation 10)")
            return

        # Calculate statistics for each generation
        all_errors = []
        all_uncertainties = []
        all_predictions = []
        all_actuals = []

        print("Per-Generation Analysis:")
        print("-" * 40)

        for gen in generations:
            gen_str = str(gen)
            gen_data = stats[gen_str]

            designs = gen_data.get('designs', [])
            predictions = gen_data['predictions']
            actual_values = gen_data['actual_values']
            errors = gen_data['errors']
            uncertainties = gen_data['uncertainties']
            ucb_scores = gen_data['ucb_scores']

            if not predictions:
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

            print(f"\nGeneration {gen} ({len(predictions)} predictions):")
            print(f"  Mean Prediction: {mean_prediction:.1f}")
            print(f"  Mean Actual: {mean_actual:.1f}")
            print(f"  Mean Error: {mean_error:.1f} ± {std_error:.1f}")
            print(f"  Mean Relative Error: {mean_relative_error:.1f}%")
            print(f"  Mean Uncertainty: {mean_uncertainty:.1f}")

            if not designs:
                designs = [f"{i + 1}" for i in range(len(predictions))]

            # Individual predictions - now including designs in the zip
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

        # Overall statistics
        print(f"\n📈 OVERALL STATISTICS:")
        print("-" * 30)
        print(f"Total predictions made: {len(all_errors)}")
        if len(all_errors) > 0:
            print(f"Mean absolute error: {np.mean(all_errors):.1f}")
            print(f"Std absolute error: {np.std(all_errors):.1f}")
            print(f"Mean uncertainty: {np.mean(all_uncertainties):.1f}")

            overall_relative_errors = [abs(p - a) / max(a, 1) * 100 for p, a in zip(all_predictions, all_actuals)]
            print(f"Mean relative error: {np.mean(overall_relative_errors):.1f}%")

            # R² calculation
            ss_res = np.sum((np.array(all_actuals) - np.array(all_predictions)) ** 2)
            ss_tot = np.sum((np.array(all_actuals) - np.mean(all_actuals)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            print(f"R² coefficient: {r2:.3f}")

        # Create visualization
        if len(all_errors) > 0:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Surrogate Prediction Analysis - Experiment {experiment_id}', fontsize=16)

            # Plot 10: Predicted vs Actual
            axes[0, 0].scatter(all_predictions, all_actuals, alpha=0.6)
            min_val = min(min(all_predictions), min(all_actuals))
            max_val = max(max(all_predictions), max(all_actuals))
            axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            axes[0, 0].set_xlabel('Predicted Fitness')
            axes[0, 0].set_ylabel('Actual Fitness')
            axes[0, 0].set_title('Predicted vs Actual Fitness')
            axes[0, 0].grid(True, alpha=0.3)

            # Plot 2: Error over generations
            gen_mean_errors = []
            gen_numbers = []
            for gen in generations:
                gen_str = str(gen)
                if stats[gen_str]['errors']:
                    gen_mean_errors.append(np.mean(stats[gen_str]['errors']))
                    gen_numbers.append(gen)

            if gen_numbers:
                axes[0, 1].plot(gen_numbers, gen_mean_errors, 'o-')
                axes[0, 1].set_xlabel('Generation')
                axes[0, 1].set_ylabel('Mean Absolute Error')
                axes[0, 1].set_title('Prediction Error Over Generations')
                axes[0, 1].grid(True, alpha=0.3)

            # Plot 3: Error vs Uncertainty
            axes[1, 0].scatter(all_uncertainties, all_errors, alpha=0.6)
            axes[1, 0].set_xlabel('Prediction Uncertainty')
            axes[1, 0].set_ylabel('Absolute Error')
            axes[1, 0].set_title('Error vs Uncertainty')
            axes[1, 0].grid(True, alpha=0.3)

            # Add correlation coefficient
            if len(all_uncertainties) > 1:
                correlation = np.corrcoef(all_uncertainties, all_errors)[0, 1]
                axes[1, 0].text(0.05, 0.95, f'Correlation: {correlation:.3f}',
                                transform=axes[1, 0].transAxes,
                                bbox=dict(boxstyle="round", facecolor='wheat'))

            # Plot 4: Uncertainty over generations
            gen_mean_uncertainties = []
            for gen in generations:
                gen_str = str(gen)
                if stats[gen_str]['uncertainties']:
                    gen_mean_uncertainties.append(np.mean(stats[gen_str]['uncertainties']))

            if gen_numbers:
                axes[1, 1].plot(gen_numbers, gen_mean_uncertainties, 's-', color='orange')
                axes[1, 1].set_xlabel('Generation')
                axes[1, 1].set_ylabel('Mean Uncertainty')
                axes[1, 1].set_title('Prediction Uncertainty Over Generations')
                axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()

            # Save plot
            plot_path = f"Experiments/{experiment_id}/Surrogate_Data/surrogate_analysis.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"\n💾 Analysis plot saved to {plot_path}")
            plt.show()

        return stats

    except FileNotFoundError as e:
        print(f"No surrogate prediction data found for experiment {experiment_id}")
        print("Make sure you've run an optimization first and that it generated predictions.")
        print(e)
        return None

def load_experiment_config(experiment_id):
    """
    Load experiment configuration from JSON file

    Args:
        experiment_id: Experiment ID to load config for

    Returns:
        dict: Configuration parameters
    """
    config_path = f"Experiments/{experiment_id}/config/experiment_config.json"

    if not os.path.exists(config_path):
        print(f"❌ Configuration file not found: {config_path}")
        return None

    try:
        with open(config_path, 'r') as f:
            config = json.load(f)

        print(f"✅ Configuration loaded from: {config_path}")
        return config

    except Exception as e:
        print(f"❌ Error loading configuration: {e}")
        return None

def print_experiment_config(experiment_id):
    """
    Load and print experiment configuration in a formatted way

    Args:
        experiment_id: Experiment ID to print config for
    """
    config = load_experiment_config(experiment_id)

    if config is None:
        return

    print("\n" + "=" * 60)
    print(f"EXPERIMENT {experiment_id} CONFIGURATION")
    print("=" * 60)

    # Print metadata first
    print(f"\n📋 METADATA:")
    print(f"  Experiment ID: {config.get('experiment_id', 'N/A')}")
    print(f"  Timestamp: {config.get('timestamp', 'N/A')}")
    print(f"  Config Version: {config.get('config_version', 'N/A')}")

    # CMA-ES Co-Design Parameters
    print(f"\n🧬 CMA-ES CO-DESIGN PARAMETERS:")
    print(f"  Initial Samples: {config.get('INITIAL_SAMPLES', 'N/A')}")
    print(f"  Number of Generations: {config.get('NUM_GENERATIONS', 'N/A')}")
    print(f"  UCB Kappa: {config.get('UCB_KAPPA', 'N/A')}")

    # CMA-ES specific parameters
    print(f"\n⚙️  CMA-ES PARAMETERS:")
    print(f"  Population Size: {config.get('CMAES_POPULATION_SIZE', 'N/A')}")
    print(f"  Initial Sigma: {config.get('CMAES_SIGMA', 'N/A')}")
    print(f"  Bounds Weight: {config.get('CMAES_BOUNDS_WEIGHT', 'N/A')}")

    # Surrogate filtering thresholds
    print(f"\n🎯 SURROGATE FILTERING:")
    print(f"  Min Predicted Fitness: {config.get('MIN_PREDICTED_FITNESS', 'N/A')}")
    print(f"  Max Policies per Generation: {config.get('MAX_POLICIES_PER_GENERATION', 'N/A')}")

    # Neural Network Parameters
    print(f"\n🧠 NEURAL NETWORK PARAMETERS:")
    print(f"  Hidden Sizes: {config.get('NN_HIDDEN_SIZES', 'N/A')}")
    print(f"  Learning Rate: {config.get('NN_LEARNING_RATE', 'N/A')}")
    print(f"  Batch Size: {config.get('NN_BATCH_SIZE', 'N/A')}")
    print(f"  Epochs: {config.get('NN_EPOCHS', 'N/A')}")
    print(f"  Dropout: {config.get('NN_DROPOUT', 'N/A')}")
    print(f"  Ensemble Size: {config.get('NN_ENSEMBLE_SIZE', 'N/A')}")

    # Design vector bounds
    print(f"\n📏 DESIGN BOUNDS:")
    bounds = config.get('BOUNDS', {})
    for param, (min_val, max_val) in bounds.items():
        print(f"  {param}: [{min_val}, {max_val}]")

    # Print any additional parameters
    standard_keys = {
        'INITIAL_SAMPLES', 'NUM_GENERATIONS', 'UCB_KAPPA',
        'CMAES_POPULATION_SIZE', 'CMAES_SIGMA', 'CMAES_BOUNDS_WEIGHT',
        'MIN_PREDICTED_FITNESS', 'MAX_POLICIES_PER_GENERATION',
        'NN_HIDDEN_SIZES', 'NN_LEARNING_RATE', 'NN_BATCH_SIZE',
        'NN_EPOCHS', 'NN_DROPOUT', 'NN_ENSEMBLE_SIZE',
        'BOUNDS', 'experiment_id', 'timestamp', 'config_version'
    }

    additional_params = {k: v for k, v in config.items() if k not in standard_keys}
    if additional_params:
        print(f"\n🔧 ADDITIONAL PARAMETERS:")
        for key, value in additional_params.items():
            print(f"  {key}: {value}")

    print("\n" + "=" * 60)

def get_next_experiment_id():
    """Get the next experiment ID"""
    if not os.path.exists("Experiments"):
        os.makedirs("Experiments")
        return 1

    existing_ids = [int(f) for f in os.listdir("Experiments") if f.isdigit()]
    return max(existing_ids, default=0) + 1


if __name__ == "__main__":
    # Choose what to run:
    OPTION = 2  # 10: Run optimization, 2: Test best design, 3: Analyze results, 4: Analyze surrogate predictions

    if OPTION == 1:
        experiment_id = 2 # get_next_experiment_id()
        print(f"Starting CMA-ES co-design experiment {experiment_id}")

        codesign = CMAESCoDesign(experiment_id)
        best_design, best_fitness = codesign.run_optimization()

        print(f"\nOptimization complete!")
        print(f"Best design: {tuple(int(x) for x in best_design)}")
        print(f"Best fitness: {best_fitness:.2f}")

    elif OPTION == 2:
        experiment_id = get_next_experiment_id() - 1
        if experiment_id < 1:
            print("No experiments found. Run optimization first.")
        else:
            print(f"Testing best design from experiment {experiment_id}")
            test_best_design(experiment_id)

    elif OPTION == 3:
        experiment_id = get_next_experiment_id() - 1
        if experiment_id < 1:
            print("No experiments found. Run optimization first.")
        else:
            print(f"Analyzing results from experiment {experiment_id}")
            analyze_results(experiment_id)

    elif OPTION == 4:
        experiment_id = get_next_experiment_id() - 1
        if experiment_id < 1:
            print("No experiments found. Run optimization first.")
        else:
            print(f"Analyzing surrogate predictions from experiment {experiment_id}")
            analyze_surrogate_predictions(experiment_id)

    elif OPTION == 5:

        experiment_id = get_next_experiment_id() - 1
        print_experiment_config(experiment_id=experiment_id)