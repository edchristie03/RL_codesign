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

# Simplified Co-Design Parameters
INITIAL_SAMPLES = 10
POPULATION_SIZE = 10
OFFSPRING_SIZE = 50  # 50 Generate many candidates but only train the best
NUM_GENERATIONS = 10
UCB_KAPPA = 2.0
MUTATION_RATE = 0.3
CROSSOVER_RATE = 0.8
TOURNAMENT_SIZE = 3

# Surrogate filtering thresholds
MIN_PREDICTED_FITNESS = 30000  # Don't train policies below this predicted fitness
MAX_POLICIES_PER_GENERATION = 5  # Limit expensive training

# Neural Network Parameters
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
    'right_finger_1': (30, 200),
    'left_finger_2': (30, 200),
    'right_finger_2': (30, 200)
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


class SimplifiedCoDesign:
    """Ultra-simplified co-design: only train policies for promising designs"""

    def __init__(self, experiment_id):
        self.experiment_id = experiment_id
        self.nn_model = None
        self.population = []  # [(design, fitness)]
        self.trained_designs = {}  # {design: {'fitness': float, 'model_path': str, 'generation': int}}
        self.surrogate_data = []  # [(design, fitness)] - only for designs we actually trained

        self.global_best_design = None
        self.global_best_fitness = float('-inf')
        self.global_best_generation = 0

        # Track surrogate prediction accuracy
        self.surrogate_stats = {}

    def create_individual(self):
        """Create a random design vector within bounds"""
        design = tuple(
            round(random.uniform(*BOUNDS[param]), 0)
            for param in ['base_width', 'left_finger_1', 'right_finger_1', 'left_finger_2', 'right_finger_2']
        )
        return design

    def train_and_evaluate_design(self, design_vector, generation):
        """Train a policy for a design and evaluate it"""
        print(f"🔧 Training policy for design: {design_vector}")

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

        offspring = set()
        while len(offspring) < OFFSPRING_SIZE:
            if random.random() < CROSSOVER_RATE and len(top_performers) >= 2:
                parent1, parent2 = random.sample(top_performers, 2)
                child = self.crossover(parent1, parent2)
            else:
                parent = random.choice(top_performers)
                child = self.mutate(parent)

            offspring.add(child)

        return list(offspring)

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
            'population': self.population,
            'global_best_design': self.global_best_design,
            'global_best_fitness': self.global_best_fitness,
            'global_best_generation': self.global_best_generation,
            'total_designs_trained': len(self.trained_designs),
            'surrogate_data_size': len(self.surrogate_data),
            'timestamp': datetime.now().isoformat()
        }

        with open(f"Experiments/{self.experiment_id}/evolution_data/generation_{generation}.pkl", 'wb') as f:
            pickle.dump(data, f)

    def run_optimization(self):
        """Run the simplified co-design optimization"""
        print("=== SIMPLIFIED CO-DESIGN OPTIMIZATION ===")

        # Initial sampling - train a few random designs
        print(f"=== Initial Sampling ({INITIAL_SAMPLES} designs) ===")
        initial_designs = [self.create_individual() for _ in range(INITIAL_SAMPLES)]

        for i, design in enumerate(initial_designs):
            print(f"Training initial design {i + 1}/{len(initial_designs)}")
            self.train_and_evaluate_design(design, generation=0)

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
            print(f"Generated {len(offspring)} offspring")

            # Select promising candidates using surrogate
            promising_candidates, prediction_data = self.select_promising_candidates(offspring, generation)

            # Train policies only for promising candidates
            print(f"Training {len(promising_candidates)} promising candidates:")
            actual_results = []
            for candidate in promising_candidates:
                if candidate not in self.trained_designs:  # Don't retrain
                    fitness = self.train_and_evaluate_design(candidate, generation)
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

        return self.global_best_design, self.global_best_fitness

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
                fig, ax1 = plt.subplots(figsize=(12, 8))

                # First y-axis (left) - Fitness
                ax1.errorbar(generations, avg_fitnesses, yerr=std_fitnesses,
                             label='Average Fitness ± Std Dev', marker='o', capsize=5, color='blue')

                ax1.plot(generations, best_fitnesses, 'r-', marker='s',
                         label='Best Fitness', linewidth=2)

                ax1.set_xlabel('Generation', fontsize=14)
                ax1.set_ylabel('Fitness', fontsize=14, color='black')
                ax1.tick_params(axis='y', labelcolor='black', labelsize=11)
                ax1.tick_params(axis='x', labelsize=11)
                ax1.grid(True, alpha=0.3)

                # Second y-axis (right) - Cumulative Designs Trained
                ax2 = ax1.twinx()
                ax2.plot(generations, designs_trained_cum, 'g--', marker='^',
                         label='Cumulative Designs Trained', linewidth=2, color='green')

                ax2.set_ylabel('Cumulative Designs Trained', fontsize=14, color='green')
                ax2.tick_params(axis='y', labelcolor='green', labelsize=11)
                ax2.set_ylim(0, 100)  # Set scale to 0-100

                # Combine legends from both axes
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc='upper left')

                plt.title(f'Fitness Evolution - Experiment {experiment_id}', fontsize=16)
                plt.tight_layout()

                # Save plot
                plot_path = f"Experiments/{experiment_id}/fitness_evolution.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(f"\nFitness evolution plot saved to: {plot_path}")

                plt.show()

    except FileNotFoundError:
        print("No results found. Run optimization first.")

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


if __name__ == "__main__":
    # Choose what to run:
    OPTION = 1  # 10: Run optimization, 2: Test best design, 3: Analyze results, 4: Analyze surrogate predictions

    if OPTION == 1:
        experiment_id = get_next_experiment_id()
        print(f"Starting simplified co-design experiment {experiment_id}")

        codesign = SimplifiedCoDesign(experiment_id)
        best_design, best_fitness = codesign.run_optimization()

        print(f"\nOptimization complete!")
        print(f"Best design: {best_design}")
        print(f"Best fitness: {best_fitness:.2f}")

    elif OPTION == 2:
        experiment_id = get_next_experiment_id() - 1
        if experiment_id < 1:
            print("No experiments found. Run optimization first.")
        else:
            print(f"Testing best design from experiment {experiment_id}")
            test_best_design(experiment_id)

    elif OPTION == 3:
        experiment_id = get_next_experiment_id() - 2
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