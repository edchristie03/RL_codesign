import sys
import os

def add_project_root_to_path(levels_up=6):
    project_root = os.path.abspath(__file__)
    for _ in range(levels_up + 1):
        project_root = os.path.dirname(project_root)
    sys.path.insert(0, project_root)
    return project_root

add_project_root_to_path(6)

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

# Simplified Co-Design Parameters
INITIAL_SAMPLES = 10
POPULATION_SIZE = 10
OFFSPRING_SIZE = 50  # 50 Generate many candidates but only train the best
NUM_GENERATIONS = 10
UCB_KAPPA = 3.0
MUTATION_RATE = 0.8
CROSSOVER_RATE = 0.8
TOURNAMENT_SIZE = 4

# Surrogate filtering thresholds
MAX_POLICIES_PER_GENERATION = 10  # Limit expensive training

# Neural Network Parameters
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

    def __init__(self, input_dim, hidden_sizes=[256, 128, 64], ensemble_size=5, dropout_rate=0.2):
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

class GACoDesign:
    """Ultra-simplified co-design: only train policies for promising designs"""

    def __init__(self, experiment_id, seed=None):
        self.experiment_id = experiment_id
        self.nn_model = None
        self.population = []  # [(design, fitness)]
        self.trained_designs = {}  # {design: {'fitness': float, 'model_path': str, 'generation': int}}
        self.surrogate_data = []  # [(design, fitness)] - only for designs we actually trained

        self.global_best_design = None
        self.global_best_fitness = float('-inf')
        self.global_best_generation = 0

        self.seed = seed if seed else None

        # Track surrogate prediction accuracy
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
                'POPULATION_SIZE': POPULATION_SIZE,
                'OFFSPRING_SIZE': OFFSPRING_SIZE,
                'NUM_GENERATIONS': NUM_GENERATIONS,
                'UCB_KAPPA': UCB_KAPPA,
                'MUTATION_RATE': MUTATION_RATE,
                'CROSSOVER_RATE': CROSSOVER_RATE,
                'TOURNAMENT_SIZE': TOURNAMENT_SIZE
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

    def create_individual(self):
        """Create a random design vector within bounds"""
        design = []
        for param, (min_val, max_val) in BOUNDS.items():
            value = round(random.uniform(min_val, max_val), 2)
            design.append(int(value))

        return tuple(design)

    def train_and_evaluate_design(self, design_vector, generation, seed=None):
        """Train a policy for a design and evaluate it"""
        print(f"🔧 Training policy for design: {design_vector}")

        N_ENVS = 8
        policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

        def make_env(vertex, rank, design_vector, render=False):
            def _init():

                env_seed = seed + rank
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

    def crossover(self, parent1, parent2):
        """Uniform crossover"""
        child = []
        for i in range(len(parent1)):
            if random.random() < 0.5:
                child.append(parent1[i])
            else:
                child.append(parent2[i])
        return tuple(child)

    def mutate(self, individual):
        """Gaussian mutation"""
        mutated = []
        bounds_list = list(BOUNDS.values())

        for i, value in enumerate(individual):
            if random.random() < MUTATION_RATE:
                noise_scale = (bounds_list[i][1] - bounds_list[i][0]) * 0.2
                new_value = value + random.gauss(0, noise_scale)
                new_value = max(bounds_list[i][0], min(bounds_list[i][1], new_value))
                mutated.append(round(new_value, 0))
            else:
                mutated.append(value)

        return tuple(mutated)

    def generate_offspring(self):
        """Generate offspring from current population"""
        if len(self.population) < 2:
            # Not enough population, generate random
            return [self.create_individual() for _ in range(OFFSPRING_SIZE)]

        # Sort population by fitness
        self.population.sort(key=lambda x: x[1], reverse=True)
        top_performers = [design for design, _ in self.population[:TOURNAMENT_SIZE]]

        offspring = []
        max_attempts = OFFSPRING_SIZE * 100  # Prevent infinite loops

        while len(offspring) < OFFSPRING_SIZE:
            if random.random() < CROSSOVER_RATE and len(top_performers) >= 2:
                parent1, parent2 = random.sample(top_performers, 2)
                child = self.crossover(parent1, parent2)
            else:
                parent = random.choice(top_performers)
                child = self.mutate(parent)

            # Check if this child is already in offspring or already trained
            if child not in offspring and child not in self.trained_designs:
                offspring.append(child)

            max_attempts -= 1
            if max_attempts <= 0:
                print("Warning: Maximum attempts reached while generating offspring.")
                break  # Prevent infinite loop

        return offspring

    def select_promising_candidates(self, candidates, generation):
        """Use surrogate to select only the most promising candidates for training"""
        print("=== Selecting Promising Candidates ===")

        if self.nn_model is None:
            # No surrogate yet, select randomly
            selected = random.sample(candidates, min(MAX_POLICIES_PER_GENERATION, len(candidates)))
            print(f"No surrogate available, randomly selecting {len(selected)} candidates")
            return selected, []

        # Get surrogate predictions for all candidates
        X_candidates = np.array([list(design) for design in candidates])
        predictions, uncertainties = self.nn_model.predict(X_candidates)

        # Score with UCB
        ucb_scores = predictions + UCB_KAPPA * uncertainties

        # Create candidate list with scores
        scored_candidates = list(zip(candidates, predictions, uncertainties, ucb_scores))

        # Sort by UCB score
        scored_candidates.sort(key=lambda x: x[3], reverse=True)

        print(f"Top {min(15, len(scored_candidates))} candidates by UCB:")
        for i, (design, pred, unc, ucb) in enumerate(scored_candidates[:15]):
            print(f"  {i + 1}. UCB={ucb:.1f} (μ={pred:.1f}, σ={unc:.1f}) {design}")

        # Filter by minimum predicted fitness and select top candidates
        promising_candidates = []
        prediction_data = []  # Store predictions for selected candidates

        for design, pred, unc, ucb in scored_candidates:
            if len(promising_candidates) >= MAX_POLICIES_PER_GENERATION:
                break

            # Only train if predicted fitness is above threshold
            if pred >= MIN_PREDICTED_FITNESS:
                promising_candidates.append(design)
                prediction_data.append((design, pred, unc, ucb))
                print(f"✅ Selected: {design} (predicted fitness: {pred:.1f})")
            else:
                print(f"❌ Rejected: {design} (predicted fitness: {pred:.1f} < {MIN_PREDICTED_FITNESS})")

        if len(promising_candidates) == 0:
            # If no candidates meet threshold, take the best one anyway
            best_candidate = scored_candidates[0]
            promising_candidates = [best_candidate[0]]
            prediction_data = [best_candidate]
            print(f"⚠️  No candidates above threshold, taking best: {promising_candidates[0]}")

        return promising_candidates, prediction_data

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

            print(f"📊 Prediction vs Actual for {design}:")
            print(f"   Predicted: {predicted:.1f} ± {uncertainty:.1f}")
            print(f"   Actual: {actual_fitness:.1f}")
            print(f"   Error: {error:.1f} ({error / max(actual_fitness, 1) * 100:.1f}%)")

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

    def update_population(self):
        """Update population with all trained designs"""
        # Population is all designs we've trained
        self.population = [(design, info['fitness']) for design, info in self.trained_designs.items()]
        self.population.sort(key=lambda x: x[1], reverse=True)

        # Keep only top designs
        self.population = self.population[:POPULATION_SIZE]

    def update_global_best(self, generation):
        """Update global best"""
        for design, fitness in self.population:
            if fitness > self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_design = design
                self.global_best_generation = generation
                print(f"🎉 NEW GLOBAL BEST: {design} with fitness {fitness:.2f}")

    def save_generation_data(self, generation):
        """Save generation data"""
        os.makedirs(f"Experiments/{self.experiment_id}/evolution_data", exist_ok=True)

        data = {
            'generation': generation,
            'population': self.population,                          # [(design, fitness)]
            'global_best_design': self.global_best_design,
            'global_best_fitness': self.global_best_fitness,
            'global_best_generation': self.global_best_generation,
            'total_designs_trained': len(self.trained_designs),
            'surrogate_data_size': len(self.surrogate_data),
            'timestamp': datetime.now().isoformat()
        }

        with open(f"Experiments/{self.experiment_id}/evolution_data/generation_{generation}.pkl", 'wb') as f:
            pickle.dump(data, f)

    def generate_initial_samples(self):
        """Generate 100k samples, cluster them, and return cluster centers"""
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from collections import defaultdict

        print("=== Generating 100,000 initial samples ===")

        # Generate 100,000 random designs
        all_samples = []
        for i in range(100000):
            design = self.create_individual()
            all_samples.append(design)

        samples_array = np.array(all_samples)

        # Standardize the features for clustering
        scaler = StandardScaler()
        samples_scaled = scaler.fit_transform(samples_array)

        # Cluster into INITIAL_SAMPLES clusters
        print(f"Clustering into {INITIAL_SAMPLES} clusters...")
        kmeans = KMeans(n_clusters=INITIAL_SAMPLES, random_state=42, n_init=10)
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

    def run_optimization(self, base_seed=None):
        """Run the simplified co-design optimization"""
        print("=== SIMPLIFIED CO-DESIGN OPTIMIZATION ===")

        # Initial sampling - train a few random designs
        print(f"=== Initial Sampling ({INITIAL_SAMPLES} designs) ===")
        initial_designs = self.generate_initial_samples()

        for i, design in enumerate(initial_designs):
            print(f"Initial design {i + 1}/{INITIAL_SAMPLES}: {design}")

        for i, design in enumerate(initial_designs):
            print(f"Training initial design {i + 1}/{len(initial_designs)}")
            self.train_and_evaluate_design(design, generation=0, seed=base_seed)

        # Fit initial surrogate
        self.fit_surrogate()

        # Initialize population
        self.update_population()
        self.update_global_best(0)
        self.save_generation_data(0)

        # Main optimization loop
        for generation in range(1, NUM_GENERATIONS + 1):
            print(f"\n{'=' * 60}")
            print(f"GENERATION {generation}/{NUM_GENERATIONS}")
            print('=' * 60)

            # Generate offspring
            offspring = self.generate_offspring()
            offspring = [tuple(int(round(x)) for x in tup) for tup in offspring]
            print(f"Generated {len(offspring)} offspring")

            # Select promising candidates using surrogate
            promising_candidates, prediction_data = self.select_promising_candidates(offspring, generation)

            # Train policies only for promising candidates
            print(f"Training {len(promising_candidates)} promising candidates:")
            actual_results = []

            for candidate_idx, candidate in enumerate(promising_candidates):
                if candidate not in self.trained_designs:
                    fitness = self.train_and_evaluate_design(candidate, generation, seed=base_seed)
                    actual_results.append(fitness)
                else:
                    # Already trained, get existing fitness
                    fitness = self.trained_designs[candidate]['fitness']
                    actual_results.append(fitness)

            # Track prediction accuracy if we have predictions
            if prediction_data and actual_results:
                self.track_prediction_accuracy(generation, prediction_data, actual_results)

            # Refit surrogate with new data
            if len(promising_candidates) > 0:
                self.fit_surrogate()

            # Update population and global best
            self.update_population()
            self.update_global_best(generation)
            self.save_generation_data(generation)

            # Print generation stats
            if self.population:
                pop_fitness = [fitness for _, fitness in self.population]
                print(f"\nGeneration {generation} Statistics:")
                print(f"  Best fitness: {max(pop_fitness):.2f}")
                print(f"  Average fitness: {np.mean(pop_fitness):.2f}")
                print(f"  Total designs trained: {len(self.trained_designs)}")
                print(f"  Surrogate dataset size: {len(self.surrogate_data)}")

        # Final results
        print(f"\n{'=' * 60}")
        print("OPTIMIZATION COMPLETE")
        print('=' * 60)
        print(f"Best design: {self.global_best_design}")
        print(f"Best fitness: {self.global_best_fitness:.2f}")
        print(f"Total designs trained: {len(self.trained_designs)}")

        # Save final results
        final_results = {
            'best_design': self.global_best_design,
            'best_fitness': self.global_best_fitness,
            'best_generation': self.global_best_generation,
            'trained_designs': self.trained_designs,
            'total_designs_trained': len(self.trained_designs),
            'parameters': {
                'initial_samples': INITIAL_SAMPLES,
                'population_size': POPULATION_SIZE,
                'offspring_size': OFFSPRING_SIZE,
                'num_generations': NUM_GENERATIONS,
                'min_predicted_fitness': MIN_PREDICTED_FITNESS,
                'max_policies_per_generation': MAX_POLICIES_PER_GENERATION
            }
        }

        os.makedirs(f"Experiments/{self.experiment_id}/evolution_data", exist_ok=True)
        with open(f"Experiments/{self.experiment_id}/evolution_data/final_results.pkl", 'wb') as f:
            pickle.dump(final_results, f)

        # Save surrogate prediction statistics
        self.save_surrogate_stats()

        return self.global_best_design, self.global_best_fitness, self.global_best_generation

class BaselineCoDesign(GACoDesign):
    """Baseline version without surrogate filtering"""

    def __init__(self, experiment_id, seed=None):
        super().__init__(experiment_id, seed=seed)
        self.method_name = "baseline"

    def select_random_candidates(self, candidates, generation):
        print("=== Baseline: Random Selection (No Surrogate) ===")

        number = min(len(candidates), POPULATION_SIZE)
        final_selected = []
        max_attempts = 1000  # Prevent infinite loop
        attempts = 0

        while len(final_selected) < number and attempts < max_attempts:

            # Sample up to what we need
            sample_size = min(len(candidates), number - len(final_selected))
            selected = random.sample(candidates, sample_size)

            for design in selected:
                if design not in final_selected:
                    final_selected.append(design)

            attempts += 1

        print(f"Selected {len(final_selected)} candidates for training")
        return final_selected, []

    def fit_surrogate(self):
        """Override - don't train surrogate for baseline"""
        print("=== Baseline: Skipping Surrogate Training ===")
        return

    def run_optimization(self, base_seed=None):
        """Run the simplified co-design optimization"""
        print("=== SIMPLIFIED CO-DESIGN OPTIMIZATION ===")

        # Main optimization loop
        for generation in range(1, NUM_GENERATIONS + 1):
            print(f"\n{'=' * 60}")
            print(f"GENERATION {generation}/{NUM_GENERATIONS}")
            print('=' * 60)

            if generation == 1:
                # Initial population
                promising_candidates = self.generate_initial_samples()
                prediction_data = []

            else:

                # Generate offspring
                offspring = self.generate_offspring()
                offspring = [tuple(int(round(x)) for x in tup) for tup in offspring]
                print(f"Generated {len(offspring)} offspring")

                # Select promising candidates using surrogate
                promising_candidates, prediction_data = self.select_random_candidates(offspring, generation)

            # Train policies only for promising candidates
            print(f"Training {len(promising_candidates)} promising candidates:")
            actual_results = []

            for candidate_idx, candidate in enumerate(promising_candidates):
                if candidate not in self.trained_designs:
                    fitness = self.train_and_evaluate_design(candidate, generation, seed=base_seed)
                    actual_results.append(fitness)
                else:
                    # Already trained, get existing fitness
                    fitness = self.trained_designs[candidate]['fitness']
                    actual_results.append(fitness)

            # Update population and global best
            self.update_population()
            self.update_global_best(generation)
            self.save_generation_data(generation)

            # Print generation stats
            if self.population:
                pop_fitness = [fitness for _, fitness in self.population]
                print(f"\nGeneration {generation} Statistics:")
                print(f"  Best fitness: {max(pop_fitness):.2f}")
                print(f"  Average fitness: {np.mean(pop_fitness):.2f}")
                print(f"  Total designs trained: {len(self.trained_designs)}")
                print(f"  Surrogate dataset size: {len(self.surrogate_data)}")

        # Final results
        print(f"\n{'=' * 60}")
        print("OPTIMIZATION COMPLETE")
        print('=' * 60)
        print(f"Best design: {self.global_best_design}")
        print(f"Best fitness: {self.global_best_fitness:.2f}")
        print(f"Total designs trained: {len(self.trained_designs)}")

        # Save final results
        final_results = {
            'best_design': self.global_best_design,
            'best_fitness': self.global_best_fitness,
            'best_generation': self.global_best_generation,
            'trained_designs': self.trained_designs,
            'total_designs_trained': len(self.trained_designs),
            'parameters': {
                'initial_samples': INITIAL_SAMPLES,
                'population_size': POPULATION_SIZE,
                'offspring_size': OFFSPRING_SIZE,
                'num_generations': NUM_GENERATIONS,
                'min_predicted_fitness': MIN_PREDICTED_FITNESS,
                'max_policies_per_generation': MAX_POLICIES_PER_GENERATION
            }
        }

        os.makedirs(f"Experiments/{self.experiment_id}/evolution_data", exist_ok=True)
        with open(f"Experiments/{self.experiment_id}/evolution_data/final_results.pkl", 'wb') as f:
            pickle.dump(final_results, f)

        # Save surrogate prediction statistics
        self.save_surrogate_stats()

        return self.global_best_design, self.global_best_fitness, self.global_best_generation

def test_best_design(experiment_id):
    """Test the best design from optimization"""
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
            results = pickle.load(f)

        best_design = results['best_design']
        design_info = results['trained_designs'][best_design]

        print(f"Testing best design: {best_design}")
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
    """Analyze optimization results"""
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
            results = pickle.load(f)

        print("\n=== Simplified Co-Design Results ===")
        print(f"Best design: {results['best_design']}")
        print(f"Best fitness: {results['best_fitness']:.2f}")
        print(f"Found in generation: {results['best_generation']}")
        print(f"Total designs trained: {results['total_designs_trained']}")

        # Print all trained designs
        print(f"\nAll Trained Designs:")
        trained_designs = [(design, info['fitness'], info['generation']) for design, info in
                           results['trained_designs'].items()]
        trained_designs.sort(key=lambda x: x[1], reverse=False)

        for i, (design, fitness, gen) in enumerate(trained_designs):
            print(f"  {i + 1}. {design} | Fitness: {fitness:.2f} | Gen: {gen}")

        # Load generation progression
        generation_files = [f for f in os.listdir(f"Experiments/{experiment_id}/evolution_data")
                            if f.startswith("generation_") and f.endswith(".pkl")]
        generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

        if generation_files:
            print(f"\nOptimization Progression:")
            print("Gen | Best Fitness | Avg Fitness | Std Fitness | Designs Trained | Population Size")
            print("-" * 75)

            # Data for plotting
            generations = []
            avg_fitnesses = []
            std_fitnesses = []
            best_fitnesses = []
            designs_trained_cum = []

            for gen_file in generation_files:
                with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                    gen_data = pickle.load(f)

                gen_num = gen_data['generation']
                generations.append(gen_num)

                if gen_data['population']:
                    fitnesses = [fitness for _, fitness in gen_data['population']]
                    best_fitness = max(fitnesses)
                    avg_fitness = np.mean(fitnesses)
                    std_fitness = np.std(fitnesses) if len(fitnesses) > 1 else 0
                    pop_size = len(gen_data['population'])
                else:
                    best_fitness = 0
                    avg_fitness = 0
                    std_fitness = 0
                    pop_size = 0

                designs_trained = gen_data['total_designs_trained']

                # Store for plotting
                avg_fitnesses.append(avg_fitness)
                std_fitnesses.append(std_fitness)
                best_fitnesses.append(best_fitness)
                designs_trained_cum.append(designs_trained)


                print(
                    f"{gen_num:3d} | {best_fitness:11.2f} | {avg_fitness:11.2f} | {std_fitness:11.2f} | {designs_trained:15d} | {pop_size:15d}")

            # Create the plot
            if generations:
                fig, ax1 = plt.subplots(figsize=(7.5, 5))

                # First y-axis (left) - Fitness
                ax1.errorbar(generations, avg_fitnesses, yerr=std_fitnesses,
                             label='Average Fitness ± Std Dev', marker='o', capsize=5, color='blue')

                ax1.plot(generations, best_fitnesses, 'r-', marker='s',
                         label='Best Fitness', linewidth=2)

                ax1.set_xlabel('Generation', fontsize=14)
                ax1.set_ylabel('Fitness', fontsize=14, color='black')
                ax1.tick_params(axis='y', labelcolor='black', labelsize=12)
                ax1.tick_params(axis='x', labelsize=12)
                ax1.set_ylim(200000, 550000)  # Set scale to 0-100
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

                plt.title(f'Population Fitness Evolution \n over Co-design Generations', fontsize=14,
                          fontweight='bold')
                plt.tight_layout()

                # Save plot
                plot_path = f"Experiments/{experiment_id}/fitness_evolution.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"\nFitness evolution plot saved to: {plot_path}")

                plt.show()

            plot_design_evolution(experiment_id=experiment_id, steps_before_screenshot=700,
                                      save_individual_frames=False)

    except FileNotFoundError:
        print("No results found. Run optimization first.")

def analyze_results_trained(experiment_id):
    """Analyze optimization results"""
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
            results = pickle.load(f)

        print("\n=== Simplified Co-Design Results ===")
        print(f"Best design: {results['best_design']}")
        print(f"Best fitness: {results['best_fitness']:.2f}")
        print(f"Found in generation: {results['best_generation']}")
        print(f"Total designs trained: {results['total_designs_trained']}")

        # Print all trained designs
        print(f"\nAll Trained Designs:")
        trained_designs = [(design, info['fitness'], info['generation']) for design, info in
                           results['trained_designs'].items()]
        trained_designs.sort(key=lambda x: x[1], reverse=False)

        for i, (design, fitness, gen) in enumerate(trained_designs):
            print(f"  {i + 1}. {design} | Fitness: {fitness:.2f} | Gen: {gen}")

        # Group trained designs by generation
        designs_by_generation = {}
        for design, info in results['trained_designs'].items():
            gen = info['generation']
            if gen not in designs_by_generation:
                designs_by_generation[gen] = []
            designs_by_generation[gen].append(info['fitness'])

        if designs_by_generation:
            print(f"\nTrained Designs Progression (Generation-wise):")
            print("Gen | Best Fitness | Avg Fitness | Std Fitness | Designs Trained")
            print("-" * 65)

            # Data for plotting
            generations = []
            avg_fitnesses = []
            std_fitnesses = []
            best_fitnesses = []
            designs_trained_cumulative = []

            # Sort generations
            sorted_generations = sorted(designs_by_generation.keys())
            cumulative_count = 0

            for gen_num in sorted_generations:
                fitnesses = designs_by_generation[gen_num]

                best_fitness = max(fitnesses)
                avg_fitness = np.mean(fitnesses)
                std_fitness = np.std(fitnesses) if len(fitnesses) > 1 else 0
                num_designs = len(fitnesses)
                cumulative_count += num_designs

                # Store for plotting
                generations.append(gen_num)
                avg_fitnesses.append(avg_fitness)
                std_fitnesses.append(std_fitness)
                best_fitnesses.append(best_fitness)
                designs_trained_cumulative.append(cumulative_count)

                print(
                    f"{gen_num:3d} | {best_fitness:11.2f} | {avg_fitness:11.2f} | {std_fitness:11.2f} | {num_designs:15d}")

            # Create the plot
            if generations:
                fig, ax1 = plt.subplots(figsize=(12, 8))

                # First y-axis (left) - Fitness
                ax1.errorbar(generations, avg_fitnesses, yerr=std_fitnesses,
                             label='Average Fitness ± Std Dev (Trained)', marker='o', capsize=5, color='blue')

                ax1.plot(generations, best_fitnesses, 'r-', marker='s',
                         label='Best Fitness (Trained)', linewidth=2)

                ax1.set_xlabel('Generation', fontsize=20)
                ax1.set_ylabel('Fitness', fontsize=20, color='black')
                ax1.tick_params(axis='y', labelcolor='black', labelsize=20)
                ax1.tick_params(axis='x', labelsize=20)
                # ax1.set_ylim(10000, 30000)
                ax1.grid(True, alpha=0.3)

                # Second y-axis (right) - Cumulative Designs Trained
                ax2 = ax1.twinx()
                ax2.plot(generations, designs_trained_cumulative, 'g--', marker='^',
                         label='Cumulative Designs Trained', linewidth=2, color='green')

                ax2.set_ylabel('Cumulative Designs Trained', fontsize=20, color='green')
                ax2.tick_params(axis='y', labelcolor='green', labelsize=20)

                # Combine legends from both axes
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=20, loc='lower right')

                plt.title(f'Trained Designs Fitness Evolution over Co-design Generations', fontsize=20,
                          fontweight='bold')
                plt.tight_layout()

                # Save plot
                plot_path = f"Experiments/{experiment_id}/fitness_evolution_trained.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"\nFitness evolution plot saved to: {plot_path}")

                plt.show()

            plot_design_evolution(experiment_id=experiment_id, steps_before_screenshot=700,
                                  save_individual_frames=False)

    except FileNotFoundError:
        print("No results found. Run optimization first.")

def plot_design_evolution(experiment_id, steps_before_screenshot=500, save_individual_frames=True):
    """
    Visualize gripper design evolution by rendering the best design from each generation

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

    # Load generation data
    evolution_dir = f"Experiments/{experiment_id}/evolution_data"

    generation_files = [f for f in os.listdir(evolution_dir)
                        if f.startswith("generation_") and f.endswith(".pkl")]
    generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    # Create output directory
    output_dir = f"Experiments/{experiment_id}/design_evolution"
    os.makedirs(output_dir, exist_ok=True)

    # Load final results to get trained designs and their models
    with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
        final_results = pickle.load(f)
    trained_designs = final_results.get('trained_designs', {})

    # Collect best designs from each generation
    design_info = []
    generation_numbers = []

    for gen_file in generation_files:
        with open(f"{evolution_dir}/{gen_file}", 'rb') as f:
            gen_data = pickle.load(f)

        gen_num = gen_data['generation']
        population = gen_data.get('population', [])  # [(design, fitness)]

        if population:
            # Sort population by fitness (descending - assuming higher is better)
            sorted_population = sorted(population, key=lambda x: x[1], reverse=True)

            # Get best design (first in sorted population)
            best_design, best_fitness = sorted_population[5]

            generation_numbers.append(gen_num)
            design_info.append({
                'generation': gen_num,
                'best_design': best_design,
                'best_fitness': best_fitness,
                'population_size': len(population)
            })

    print(f"Found {len(design_info)} generations to visualize")

    # Print design evolution summary
    print("\nDesign Evolution Summary (Best Designs):")
    print("Gen | Best Design        | Fitness | Pop Size")
    print("-" * 55)
    for info in design_info:
        design_str = str(info['best_design'])
        print(
            f"{info['generation']:3d} | {design_str:18s} | {info['best_fitness']:7.2f} | {info['population_size']:8d}")

    # Create environments and capture screenshots
    screenshot_paths = []

    for i, info in enumerate(design_info):
        gen_num = info['generation']
        design = info['best_design']

        try:
            # Find the trained model for this design
            model_path = None
            stats_path = None

            if design in trained_designs:
                model_info = trained_designs[design]
                # Get model path from trained designs data
                model_path = model_info.get('model_path')
                stats_path = model_info.get('stats_path')

                # Check if the model path exists, if not try with .zip extension
                if model_path and os.path.exists(model_path):
                    print(f"  Using trained model: {model_path}")
                elif model_path and os.path.exists(model_path + '.zip'):
                    model_path = model_path + '.zip'
                else:
                    print(
                        f"  Model path issue - path: {model_path}, exists: {os.path.exists(model_path) if model_path else False}")
                    # Try to construct path based on design_id and generation
                    design_id = model_info.get('design_id', 0)
                    generation = model_info.get('generation', 0)
                    model_path = f"Experiments/{experiment_id}/models/design_{design_id}_gen{generation}/best_model"
                    print(f"  Trying constructed path: {model_path}")
                    if os.path.exists(model_path):
                        print(f"  Found model at constructed path: {model_path}")
                    elif os.path.exists(model_path + '.zip'):
                        model_path = model_path + '.zip'
                        print(f"  Found model at constructed path (zip): {model_path}")
                    else:
                        print(f"  Constructed path also doesn't exist")
                        model_path = None
            else:
                print(f"  Design {design} not found in trained_designs")

            # Create environment with the best design
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

            # Create vectorized environment like in test_best_design
            test_env = DummyVecEnv(
                [lambda: Environment(vertex, training=False, render_mode="rgb_array", design_vector=design)])

            # Load trained model if available
            if model_path and os.path.exists(model_path):
                try:
                    from stable_baselines3 import PPO
                    model = PPO.load(model_path)
                    use_trained_model = True

                    # Apply normalization if stats file exists
                    if stats_path and os.path.exists(stats_path):
                        test_env = VecNormalize.load(stats_path, test_env)
                    else:
                        test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

                    test_env.training = False

                except Exception as e:
                    print(f"  Could not load model: {e}, using random actions")
                    use_trained_model = False
            else:
                print(f"  No trained model found for design {design}, using random actions")
                use_trained_model = False

            # Reset environment
            obs = test_env.reset()

            # Take steps with trained model or random actions
            for step in range(steps_before_screenshot):
                if use_trained_model:
                    action, _ = model.predict(obs, deterministic=True)
                else:
                    # Use semi-intelligent random actions
                    action = test_env.action_space.sample()

                # Handle both old (4 values) and new (5 values) gym API
                step_result = test_env.step(action)
                if len(step_result) == 5:
                    obs, reward, terminated, truncated, info_step = step_result
                    done = terminated or truncated
                else:
                    obs, reward, done, info_step = step_result

                if done:
                    # Don't reset - let it continue in the done state or break
                    print(f"  Step {step + 1}: Environment done, breaking loop")
                    break

            # Capture screenshot from the underlying environment
            # Get the underlying environment from the VecEnv wrapper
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
                print(f"  Warning: render() returned {type(frame)}, could not convert")
                underlying_env.close()
                continue

            # Ensure frame is uint8 format
            if frame.dtype != np.uint8:
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = frame.astype(np.uint8)

            # Save individual frame if requested
            if save_individual_frames:
                frame_path = f"{output_dir}/generation_{gen_num:02d}_best_design.png"
                Image.fromarray(frame).save(frame_path)
                screenshot_paths.append(frame_path)
            else:
                screenshot_paths.append(frame)

            # Update design info with frame
            info['frame'] = frame

            test_env.close()

        except Exception as e:
            import traceback
            print(f"  Error rendering generation {gen_num}: {e}")
            print(f"  Traceback: {traceback.format_exc()}")
            continue

    if not any('frame' in info for info in design_info):
        print("No screenshots captured successfully!")
        return

    # Create combined visualization
    print("Creating combined evolution plot...")

    # Filter out designs without frames
    valid_designs = [info for info in design_info if 'frame' in info]
    valid_designs = [info for info in valid_designs if info['generation'] in [1, 5, 10]]
    n_designs = len(valid_designs)

    if n_designs == 0:
        print("No valid frames to display!")
        return

    # Calculate grid size for subplots
    cols = min(4, n_designs)  # Max 4 columns
    rows = (n_designs + cols - 1) // cols  # Ceiling division

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    fig.suptitle(f'Genetic Algorithm Gripper Design Evolution', fontsize=16, fontweight='bold')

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
        title += f"Design: {info['best_design']}\n"
        # title += f"Fitness: {info['best_fitness']:.2f}\n"
        # title += f"Pop Size: {info['population_size']}"
        ax.set_title(title, fontsize=10)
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
    combined_path = f"{output_dir}/median_design_evolution_combined.png"
    plt.savefig(combined_path, dpi=200, bbox_inches='tight')
    print(f"Combined evolution plot saved to: {combined_path}")
    plt.show()

    # Create GIF animation if we have multiple frames
    if len(valid_designs) > 1 and save_individual_frames:
        try:
            print("Creating GIF animation...")

            frames = []
            for i, info in enumerate(valid_designs):
                if i < len(screenshot_paths) and os.path.exists(screenshot_paths[i]):
                    img = Image.open(screenshot_paths[i])

                    # Add text overlay with generation info
                    from PIL import ImageDraw, ImageFont
                    draw = ImageDraw.Draw(img)

                    # Try to use a decent font
                    try:
                        font = ImageFont.truetype("arial.ttf", 20)
                    except:
                        font = ImageFont.load_default()

                    text = f"Gen {info['generation']} (Best): {info['best_design']} (Fitness: {info['best_fitness']:.2f})"

                    # Add background rectangle for text
                    bbox = draw.textbbox((10, 10), text, font=font)
                    draw.rectangle([bbox[0] - 5, bbox[1] - 5, bbox[2] + 5, bbox[3] + 5],
                                   fill='white', outline='black')
                    draw.text((10, 10), text, fill='black', font=font)

                    frames.append(img)

            if frames:
                gif_path = f"{output_dir}/best_design_evolution.gif"
                frames[0].save(
                    gif_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=1500,  # 1.5 seconds per frame
                    loop=0
                )
                print(f"GIF animation saved to: {gif_path}")

        except Exception as e:
            print(f"Error creating GIF: {e}")

    # Print final summary
    print(f"\nBest Design Evolution Summary:")
    print(f"Generations visualized: {len(valid_designs)}")
    if valid_designs:
        initial_design = valid_designs[0]['best_design']
        final_design = valid_designs[-1]['best_design']
        print(f"Initial best design (Gen {valid_designs[0]['generation']}): {initial_design}")
        print(f"Final best design (Gen {valid_designs[-1]['generation']}): {final_design}")

        # Calculate parameter changes
        print("\nParameter Evolution (Best Designs):")
        param_names = ['left_finger_1', 'amount']
        for i in range(min(len(initial_design), len(param_names))):
            initial_val = initial_design[i]
            final_val = final_design[i]
            change = final_val - initial_val
            print(f"  {param_names[i]}: {initial_val} → {final_val} (Δ{change:+.0f})")

    return design_info

def plot_median_design_evolution(experiment_id, steps_before_screenshot=500, save_individual_frames=True):
    """
    Visualize gripper design evolution by rendering the median design from each generation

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

    # Load generation data
    evolution_dir = f"Experiments/{experiment_id}/evolution_data"

    generation_files = [f for f in os.listdir(evolution_dir)
                        if f.startswith("generation_") and f.endswith(".pkl")]
    generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    # Create output directory
    output_dir = f"Experiments/{experiment_id}/design_evolution"
    os.makedirs(output_dir, exist_ok=True)

    # Load final results to get trained designs and their models
    with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'rb') as f:
        final_results = pickle.load(f)
    trained_designs = final_results.get('trained_designs', {})

    # Collect median designs from each generation
    design_info = []
    generation_numbers = []

    for gen_file in generation_files:
        with open(f"{evolution_dir}/{gen_file}", 'rb') as f:
            gen_data = pickle.load(f)

        gen_num = gen_data['generation']
        population = gen_data.get('population', [])  # [(design, fitness)]

        if population:
            # Sort population by fitness (descending - assuming higher is better)
            sorted_population = sorted(population, key=lambda x: x[1], reverse=True)

            # Get median design (middle of sorted population)
            median_idx = len(sorted_population) // 2
            median_design, median_fitness = sorted_population[median_idx]

            generation_numbers.append(gen_num)
            design_info.append({
                'generation': gen_num,
                'median_design': median_design,
                'median_fitness': median_fitness,
                'population_size': len(population)
            })

    print(f"Found {len(design_info)} generations to visualize")

    # Print design evolution summary
    print("\nDesign Evolution Summary (Median Designs):")
    print("Gen | Median Design      | Fitness | Pop Size")
    print("-" * 55)
    for info in design_info:
        design_str = str(info['median_design'])
        print(
            f"{info['generation']:3d} | {design_str:18s} | {info['median_fitness']:7.2f} | {info['population_size']:8d}")

    # Create environments and capture screenshots
    screenshot_paths = []

    for i, info in enumerate(design_info):
        gen_num = info['generation']
        design = info['median_design']

        try:
            # Find the trained model for this design
            model_path = None
            stats_path = None

            if design in trained_designs:
                model_info = trained_designs[design]
                # Get model path from trained designs data
                model_path = model_info.get('model_path')
                stats_path = model_info.get('stats_path')

                # Check if the model path exists, if not try with .zip extension
                if model_path and os.path.exists(model_path):
                    print(f"  Using trained model: {model_path}")
                elif model_path and os.path.exists(model_path + '.zip'):
                    model_path = model_path + '.zip'
                else:
                    print(
                        f"  Model path issue - path: {model_path}, exists: {os.path.exists(model_path) if model_path else False}")
                    # Try to construct path based on design_id and generation
                    design_id = model_info.get('design_id', 0)
                    generation = model_info.get('generation', 0)
                    model_path = f"Experiments/{experiment_id}/models/design_{design_id}_gen{generation}/best_model"
                    print(f"  Trying constructed path: {model_path}")
                    if os.path.exists(model_path):
                        print(f"  Found model at constructed path: {model_path}")
                    elif os.path.exists(model_path + '.zip'):
                        model_path = model_path + '.zip'
                        print(f"  Found model at constructed path (zip): {model_path}")
                    else:
                        print(f"  Constructed path also doesn't exist")
                        model_path = None
            else:
                print(f"  Design {design} not found in trained_designs")

            # Create environment with the median design
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

            # Create vectorized environment like in test_best_design
            test_env = DummyVecEnv(
                [lambda: Environment(vertex, training=False, render_mode="rgb_array", design_vector=design)])

            # Load trained model if available
            if model_path and os.path.exists(model_path):
                try:
                    from stable_baselines3 import PPO
                    model = PPO.load(model_path)
                    use_trained_model = True

                    # Apply normalization if stats file exists
                    if stats_path and os.path.exists(stats_path):
                        test_env = VecNormalize.load(stats_path, test_env)
                    else:
                        test_env = VecNormalize(test_env, norm_obs=True, norm_reward=False, training=False)

                    test_env.training = False

                except Exception as e:
                    print(f"  Could not load model: {e}, using random actions")
                    use_trained_model = False
            else:
                print(f"  No trained model found for design {design}, using random actions")
                use_trained_model = False

            # Reset environment
            obs = test_env.reset()

            # Take steps with trained model or random actions
            for step in range(steps_before_screenshot):
                if use_trained_model:
                    action, _ = model.predict(obs, deterministic=True)
                else:
                    # Use semi-intelligent random actions
                    action = test_env.action_space.sample()

                # Handle both old (4 values) and new (5 values) gym API
                step_result = test_env.step(action)
                if len(step_result) == 5:
                    obs, reward, terminated, truncated, info_step = step_result
                    done = terminated or truncated
                else:
                    obs, reward, done, info_step = step_result

                if done:
                    # Don't reset - let it continue in the done state or break
                    print(f"  Step {step + 1}: Environment done, breaking loop")
                    break

            # Capture screenshot from the underlying environment
            # Get the underlying environment from the VecEnv wrapper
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
                print(f"  Warning: render() returned {type(frame)}, could not convert")
                underlying_env.close()
                continue

            # Ensure frame is uint8 format
            if frame.dtype != np.uint8:
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                else:
                    frame = frame.astype(np.uint8)

            # Save individual frame if requested
            if save_individual_frames:
                frame_path = f"{output_dir}/generation_{gen_num:02d}_median_design.png"
                Image.fromarray(frame).save(frame_path)
                screenshot_paths.append(frame_path)
            else:
                screenshot_paths.append(frame)

            # Update design info with frame
            info['frame'] = frame

            test_env.close()

        except Exception as e:
            import traceback
            print(f"  Error rendering generation {gen_num}: {e}")
            print(f"  Traceback: {traceback.format_exc()}")
            continue

    if not any('frame' in info for info in design_info):
        print("No screenshots captured successfully!")
        return

    # Create combined visualization
    print("Creating combined evolution plot...")

    # Filter out designs without frames
    valid_designs = [info for info in design_info if 'frame' in info]
    valid_designs = [info for info in valid_designs if info['generation'] in [1, 5, 10]]
    n_designs = len(valid_designs)

    if n_designs == 0:
        print("No valid frames to display!")
        return

    # Calculate grid size for subplots
    cols = min(4, n_designs)  # Max 4 columns
    rows = (n_designs + cols - 1) // cols  # Ceiling division

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    fig.suptitle(f'Gripper Design Evolution (Median Designs) - Experiment {experiment_id}', fontsize=16)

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
        title = f"Gen {info['generation']}\n"
        # title += f"Design: {info['median_design']}\n"
        title += f"Fitness: {info['median_fitness']:.2f}\n"
        # title += f"Pop Size: {info['population_size']}"
        ax.set_title(title, fontsize=10)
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
    combined_path = f"{output_dir}/median_design_evolution_combined.png"
    plt.savefig(combined_path, dpi=200, bbox_inches='tight')
    print(f"Combined evolution plot saved to: {combined_path}")
    plt.show()

    # Create GIF animation if we have multiple frames
    if len(valid_designs) > 1 and save_individual_frames:
        try:
            print("Creating GIF animation...")

            frames = []
            for i, info in enumerate(valid_designs):
                if i < len(screenshot_paths) and os.path.exists(screenshot_paths[i]):
                    img = Image.open(screenshot_paths[i])

                    # Add text overlay with generation info
                    from PIL import ImageDraw, ImageFont
                    draw = ImageDraw.Draw(img)

                    # Try to use a decent font
                    try:
                        font = ImageFont.truetype("arial.ttf", 20)
                    except:
                        font = ImageFont.load_default()

                    text = f"Gen {info['generation']} (Median): {info['median_design']} (Fitness: {info['median_fitness']:.2f})"

                    # Add background rectangle for text
                    bbox = draw.textbbox((10, 10), text, font=font)
                    draw.rectangle([bbox[0] - 5, bbox[1] - 5, bbox[2] + 5, bbox[3] + 5],
                                   fill='white', outline='black')
                    draw.text((10, 10), text, fill='black', font=font)

                    frames.append(img)

            if frames:
                gif_path = f"{output_dir}/median_design_evolution.gif"
                frames[0].save(
                    gif_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=1500,  # 1.5 seconds per frame
                    loop=0
                )
                print(f"GIF animation saved to: {gif_path}")

        except Exception as e:
            print(f"Error creating GIF: {e}")

    # Print final summary
    print(f"\nMedian Design Evolution Summary:")
    print(f"Generations visualized: {len(valid_designs)}")
    if valid_designs:
        initial_design = valid_designs[0]['median_design']
        final_design = valid_designs[-1]['median_design']
        print(f"Initial median design (Gen {valid_designs[0]['generation']}): {initial_design}")
        print(f"Final median design (Gen {valid_designs[-1]['generation']}): {final_design}")

        # Calculate parameter changes
        print("\nParameter Evolution (Median Designs):")
        param_names = ['left_finger_1', 'amount']
        for i in range(min(len(initial_design), len(param_names))):
            initial_val = initial_design[i]
            final_val = final_design[i]
            change = final_val - initial_val
            print(f"  {param_names[i]}: {initial_val} → {final_val} (Δ{change:+.0f})")

    return design_info

def get_next_experiment_id():
    """Get the next experiment ID"""
    if not os.path.exists("Experiments"):
        os.makedirs("Experiments")
        return 1

    existing_ids = [int(f) for f in os.listdir("Experiments") if f.isdigit()]
    return max(existing_ids, default=0) + 1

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
                from scipy.stats import spearmanr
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
    ax2.set_title(f'GA Surrogate Spearman Rank Coefficient\nOver Generations (Average across {n_seeds} seeds)',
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
        print(f"🔧 EXPERIMENT {experiment_id} CONFIGURATION")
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
        print(f"\n🧬 **CO-DESIGN PARAMETERS**")
        print(f"   Initial Samples: **{codesign_params.get('INITIAL_SAMPLES', 'N/A')}**")
        print(f"   Population Size: **{codesign_params.get('POPULATION_SIZE', 'N/A')}**")
        print(f"   Offspring Size: **{codesign_params.get('OFFSPRING_SIZE', 'N/A')}**")
        print(f"   Number of Generations: **{codesign_params.get('NUM_GENERATIONS', 'N/A')}**")
        print(f"   UCB Kappa: **{codesign_params.get('UCB_KAPPA', 'N/A')}**")
        print(f"   Mutation Rate: **{codesign_params.get('MUTATION_RATE', 'N/A')}**")
        print(f"   Crossover Rate: **{codesign_params.get('CROSSOVER_RATE', 'N/A')}**")
        print(f"   Tournament Size: **{codesign_params.get('TOURNAMENT_SIZE', 'N/A')}**")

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
                                codesign_params.get('MAX_POLICIES_PER_GENERATION', 0)) / total_combinations) * 100
        print(f"   Search space coverage: **{coverage_percentage:.6f}%**")

        print(f"\n{'=' * 60}\n")

    except FileNotFoundError:
        print(f"❌ Configuration file not found for experiment {experiment_id}")
        print(f"   Make sure the experiment has been run and saved properly.")
    except json.JSONDecodeError as e:
        print(f"❌ Error reading configuration file: {e}")
    except Exception as e:
        print(f"❌ Unexpected error reading configuration: {e}")

def run_controlled_comparison(base_experiment_id, n_runs=3):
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

        # if run == 0:
        #
        #     with open(f'Experiments/{surrogate_exp_id}/evolution_data/final_results.pkl', 'rb') as f:
        #         final_results = pickle.load(f)
        #
        #     print(f"Using existing results from {surrogate_exp_id} for run {run}")
        #
        #     surrogate_design = final_results['best_design']
        #     surrogate_fitness = final_results['best_fitness']
        #     best_generation = final_results['best_generation']
        #     trained_designs = final_results['trained_designs']
        #
        #     surrogate_exp = GACoDesign(surrogate_exp_id)
        #     surrogate_exp.trained_designs = trained_designs
        # else:

        surrogate_exp = GACoDesign(surrogate_exp_id, seed=seed)
        surrogate_design, surrogate_fitness, best_generation = surrogate_exp.run_optimization(base_seed=seed)

        surrogate_results.append({
            'experiment_id': surrogate_exp_id,
            'final_fitness': surrogate_fitness,
            'design': surrogate_design,
            'designs_trained': len(surrogate_exp.trained_designs),
            'best_generation': best_generation,
            'method': 'surrogate'
        })

        analyze_results(surrogate_exp_id)
        analyze_surrogate_predictions(surrogate_exp_id)

        # Reset seeds to same values for fair comparison
        set_all_seeds(seed)

        # Run baseline version
        print("🎲 Running BASELINE method...")
        baseline_exp_id = f"Comparisons/{base_experiment_id}/baseline_run{run}"
        baseline_exp = BaselineCoDesign(baseline_exp_id, seed=seed)
        baseline_design, baseline_fitness, best_generation = baseline_exp.run_optimization(base_seed=seed)
        baseline_results.append({
            'experiment_id': baseline_exp_id,
            'final_fitness': baseline_fitness,
            'design': baseline_design,
            'designs_trained': len(baseline_exp.trained_designs),
            'best_generation': best_generation,
            'method': 'baseline'
        })

        analyze_results(baseline_exp_id)

        print(f"Run {run + 1} Results:")
        print(f"  Surrogate: {surrogate_fitness:.2f} ({len(surrogate_exp.trained_designs)} designs)")
        print(f"  Baseline:  {baseline_fitness:.2f} ({len(baseline_exp.trained_designs)} designs)")

        # Save results after each seed
        with open(f'Experiments/Comparisons/{base_experiment_id}/results.json', 'w') as f:
            json.dump({'surrogate_results': surrogate_results, 'baseline_results': baseline_results}, f, indent=2, default=str)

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

def average_comparison_seeds(base_experiment_id, n_runs=3):
    """Average results from multiple comparison runs with statistical significance testing"""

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
            surrogate_gens, surrogate_avg, surrogate_best, surrogate_designs = return_averages(
                surrogate_generation_files, surrogate_exp_id)
            baseline_gens, baseline_avg, baseline_best, baseline_designs = return_averages(baseline_generation_files,
                                                                                           baseline_exp_id)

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
    fitness_max = max(all_avg_values) * 1.1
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
    fig.suptitle(f'GA Fitness Evolution Comparison Across {n_runs} Seeds',
                 fontsize=14, fontweight='bold', y=0.98)  # Reduced from 20, adjusted y position
    plt.tight_layout()

    # Save plot
    os.makedirs(f"Experiments/{base_experiment_id}", exist_ok=True)
    plot_path = f"Experiments/{base_experiment_id}/seed_averaged_fitness_evolution.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nAverage fitness evolution plot saved to: {plot_path}")

    plt.show()

    # Print summary statistics
    print(f"\n=== CROSS-SEED COMPARISON SUMMARY ===")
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

def return_averages(generation_files, experiment_id):
    """Extract average data from generation files"""

    generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    # Data for plotting
    generations = []
    avg_fitnesses = []
    best_fitnesses = []
    designs_trained_cum = []

    for gen_file in generation_files:
        try:
            with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                gen_data = pickle.load(f)

            gen_num = gen_data['generation']
            generations.append(gen_num)

            if gen_data['population']:
                fitnesses = [fitness for _, fitness in gen_data['population']]
                best_fitness = max(fitnesses)
                avg_fitness = np.mean(fitnesses)
            else:
                best_fitness = 0
                avg_fitness = 0

            designs_trained = gen_data.get('total_designs_trained', 0)

            # Store for plotting
            avg_fitnesses.append(avg_fitness)
            best_fitnesses.append(best_fitness)
            designs_trained_cum.append(designs_trained)

        except Exception as e:
            print(f"Error processing {gen_file}: {e}")
            continue

    return generations, avg_fitnesses, best_fitnesses, designs_trained_cum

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
            'n_runs': len(surrogate_results)
        },
        'surrogate_results': surrogate_results,
        'baseline_results': baseline_results,
        'experimental_parameters': {
            'initial_samples': INITIAL_SAMPLES,
            'population_size': POPULATION_SIZE,
            'offspring_size': OFFSPRING_SIZE,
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
    axes[0].set_title('Final Fitness Comparison\n(Higher is Better)')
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
    axes[1].set_title('Sample Efficiency Comparison\n(Higher is Better)')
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
    fig.suptitle(f'Method Comparison Results: {base_experiment_id}',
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
        ax1.set_title('Genetic Algorithm Key Exploration Metrics (100 Designs in 15D Space) \n Averaged over 9 Seeds', fontsize=14, fontweight='bold')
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