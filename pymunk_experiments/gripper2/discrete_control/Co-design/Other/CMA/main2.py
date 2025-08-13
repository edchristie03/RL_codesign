from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pymunk_experiments.gripper2.discrete_control.RL.environment import Environment
import numpy as np
import pickle
import os
from datetime import datetime
import cma
from natsort import natsorted

shape_name, vertex =  "Wide_rectangle", [(-150, -30), (150, -30), (150, 30), (-150, 30)] #"Equi Triangle", [(-30, -30), (30, -30), (0, 30)] # "Square", [(-30, -30), (30, -30), (30, 30), (-30, 30)] #

# CMA-ES Parameters
LAMBDA = 10  # Population size (offspring per generation)
SIGMA0 = np.array([100, 40, 40, 40, 40])  # Initial standard deviation
MAX_GENERATIONS = 10  # Maximum number of complete generations
# MAX_EVALUATIONS will be calculated as LAMBDA * MAX_GENERATIONS

# Design vector bounds
BOUNDS = np.array([
    [50, 450],  # base_width
    [30, 200],  # left_finger_1
    [30, 200],  # right_finger_1
    [30, 200],  # left_finger_2
    [30, 200]  # right_finger_2
])

# Initial mean (center of search space)
INITIAL_MEAN = np.mean(BOUNDS, axis=1)

def make_env(vertex, rank, design_vector, render=False):
    """Factory that creates a fresh environment in its own process."""

    def _init():
        env = Environment(vertex, training=True, render_mode="human" if render else None,
                          design_vector=design_vector)
        env = Monitor(env)  # keeps episode stats
        return env

    return _init

class SaveBestWithStats(EvalCallback):
    def __init__(self, *args, vecnormalize, id, generation, experiment_id, **kwargs):
        super().__init__(*args, **kwargs)
        self.vecnormalize = vecnormalize  # the training wrapper
        self.experiment_id = experiment_id  # store experiment ID for saving
        self.generation = generation  # store generation for saving
        self.id = id  # store model ID for saving

    def _on_step(self) -> bool:
        # run the usual evaluation logic
        old_reward = self.best_mean_reward
        continue_training = super()._on_step()

        if self.best_mean_reward > old_reward:
            stats_dir = f"Experiments/{self.experiment_id}/normalise_stats"
            os.makedirs(stats_dir, exist_ok=True)
            self.vecnormalize.save(f"{stats_dir}/vecnormalize_stats_{shape_name}_Gen{self.generation}_ID_{self.id}.pkl")

        return continue_training

def train_from_scratch(id, design_vector, generation, experiment_id):
    """Train a PPO model for a given design vector"""
    N_ENVS = 8  # Number of parallel environments

    # Define the policy network architecture
    policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

    # Training envs (headless, parallel)
    train_env = SubprocVecEnv([make_env(vertex, i, design_vector) for i in range(N_ENVS)], start_method="spawn")
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False)

    # Env for saving best model
    eval_env = DummyVecEnv([make_env(vertex, 0, design_vector, render=True)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    # Copy the observation normalization stats from the training env to the eval env
    eval_env.obs_rms = train_env.obs_rms

    # Stop training if no model improvement after 10 evaluations
    stop_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=100,
        min_evals=1,
        verbose=1)

    models_dir = f"Experiments/{experiment_id}/models/{shape_name}_Gen{generation}_ID_{id}"
    os.makedirs(models_dir, exist_ok=True)

    best_ckpt = SaveBestWithStats(
        eval_env,
        vecnormalize=train_env,
        id=id,
        generation=generation,
        experiment_id=experiment_id,
        best_model_save_path=models_dir,
        n_eval_episodes=5,
        eval_freq=6250, # 8 * 6250 = 50,000 steps
        deterministic=True,
        render=False,
        verbose=0,
        callback_after_eval=stop_callback
    )

    # Make callback to run 10 episode every eval_freq steps
    eval_callback = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=10000000, render=False, verbose=0, deterministic=True)

    # Instantiate PPO on the train_env, pass the callback to learn()
    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=256,  # 256 × 8 = 2048 steps / update
        batch_size=512,  # must divide N_ENVS × N_STEPS
        verbose=0,
        tensorboard_log=f"Experiments/{experiment_id}/ppo_gripper_tensorboard/",
        policy_kwargs=policy_kwargs,
        ent_coef=0.05,
        learning_rate=1e-3,
    )

    model.learn(total_timesteps=5000000, callback=[eval_callback, best_ckpt])
    print(f"Training complete and model saved for Gen{generation}_ID{id}")

    train_env.close()
    eval_env.close()

def warm_start_train(id, design_vector, generation, experiment_id):

    N_ENVS = 8

    sim_id, sim_gen = get_most_similar(design_vector, experiment_id)

    stats_dir = f"Experiments/{experiment_id}/normalise_stats/vecnormalize_stats_{shape_name}_Gen{sim_gen}_ID_{sim_id}.pkl"

    # Training envs (headless, parallel)
    train_env = SubprocVecEnv([make_env(vertex, i, design_vector) for i in range(N_ENVS)], start_method="spawn")
    train_env = VecNormalize.load(f"{stats_dir}", train_env)
    train_env.training = True

    model = PPO.load(f"Experiments/{experiment_id}/models/{shape_name}_Gen{sim_gen}_ID_{sim_id}/best_model", env=train_env, tensorboard_log=f"Experiments/{experiment_id}/ppo_gripper_tensorboard/")

    model.learning_rate = 1e-3

    # Env for saving best model
    eval_env = DummyVecEnv([make_env(vertex, 0, design_vector, render=True)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    # Copy the observation normalization stats from the training env to the eval env
    eval_env.obs_rms = train_env.obs_rms

    # Stop training if no model improvement after 10 evaluations
    stop_callback = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=100,
        min_evals=1,
        verbose=1)

    models_dir = f"Experiments/{experiment_id}/models/{shape_name}_Gen{generation}_ID_{id}"
    os.makedirs(models_dir, exist_ok=True)
    best_ckpt = SaveBestWithStats(
        eval_env,
        vecnormalize=train_env,
        id=id,
        generation=generation,
        experiment_id=experiment_id,
        best_model_save_path=models_dir,
        n_eval_episodes=5,
        eval_freq=6250,  # 8 * 12500 = 100000 steps
        deterministic=True,
        render=False,
        verbose=0,
        callback_after_eval=stop_callback
    )

    # Make callback to run 10 episode every eval_freq steps
    eval_callback = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=10000000, render=False, verbose=0,
                                 deterministic=True)

    model.learn(total_timesteps=5000000, callback=[eval_callback, best_ckpt])
    print(f"Training complete and model saved for Gen{generation}_ID{id}")

    train_env.close()
    eval_env.close()

def get_most_similar(design_vector, experiment_id):
    # Load generation data for similarity analysis
    generation_files = [f for f in os.listdir(f"Experiments/{experiment_id}/evolution_data") if
                        f.startswith("generation_") and f.endswith(".pkl")]

    generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    best_similarity = float('inf')  # We'll use Euclidean distance (lower is better)
    most_similar_id = None
    most_similar_gen = None
    most_similar_design = None

    for gen_file in generation_files:
        with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
            gen_data = pickle.load(f)

        gen_num = gen_data['generation']

        # Compare current design_vector with all individuals in this generation
        population = np.array(gen_data['population'])

        for i, individual in enumerate(population):
            # Calculate Euclidean distance between design_vector and this individual
            distance = np.linalg.norm(design_vector - individual)

            if distance < best_similarity:
                best_similarity = distance
                most_similar_id = i + 1  # IDs are 10-indexed
                most_similar_gen = gen_num
                most_similar_design = individual

    print(f"\nMost similar design found:")
    print(f"  Generation: {most_similar_gen}")
    print(f"  ID: {most_similar_id}")
    print(f"  Distance: {best_similarity:.2f}")
    print(f"  Design: {np.round(most_similar_design).astype(int)}")

    return most_similar_id, most_similar_gen

def evaluate_model(id, design_vector, generation, experiment_id):
    """Evaluate a trained model and return fitness score"""
    # Load the trained policy
    model_path = f"Experiments/{experiment_id}/models/{shape_name}_Gen{generation}_ID_{id}/best_model"
    model = PPO.load(model_path)

    # Create a fresh env in human‐render mode
    stats_path = f"Experiments/{experiment_id}/normalise_stats/vecnormalize_stats_{shape_name}_Gen{generation}_ID_{id}.pkl"
    test_env = DummyVecEnv([lambda: Environment(vertex, training=False, render_mode="human", design_vector=design_vector)])
    test_env = VecNormalize.load(stats_path, test_env)
    test_env.training = False  # freeze stats, use them consistently

    # Run N test episodes
    N = 10  # Multiple episodes for more robust evaluation
    returns = []
    success_count = 0

    for ep in range(1, N + 1):
        obs = test_env.reset()
        done = False
        total_reward = 0.0

        while not done:
            # deterministic=True for consistent playback
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = test_env.step(action)
            total_reward += reward
            test_env.render()  if ep == 0 else None

            if info[0].get('success', False):
                success_count += 1

        returns.append(total_reward)

    avg_return = np.mean(returns)
    success_rate = success_count / N

    # Fitness function: combine average return and success rate
    fitness = avg_return * (0.1 + success_rate)

    test_env.close()
    return fitness, success_rate

def clip_to_bounds(x, bounds):
    """Clip solution to bounds and enforce asymmetry constraint"""
    # First clip to bounds
    clipped = np.clip(x, bounds[:, 0], bounds[:, 1])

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

def objective_function(design_vector, generation, id, experiment_id):
    """
    Objective function for CMA-ES optimization.
    Returns negative fitness since CMA-ES minimizes.
    """

    print(f"Evaluating Gen{generation}_ID{id} with design: {np.round(design_vector).astype(int)}")

    # Train the model
    if generation < 100:
        train_from_scratch(id, design_vector, generation, experiment_id)
    else:
        warm_start_train(id, design_vector, generation, experiment_id)

    # Evaluate the model
    fitness, success_rate = evaluate_model(id, design_vector, generation, experiment_id)

    print(f"Gen{generation}_ID{id} - Fitness: {fitness:.2f} - Success Rate: {success_rate:.2f}")


    # Return negative fitness (CMA-ES minimizes)
    return -fitness

def save_generation_data(generation, population, fitness_values, best_individual, best_fitness, best_id, es, experiment_id):
    """Save generation data to file"""
    os.makedirs(f"Experiments/{experiment_id}/evolution_data", exist_ok=True)

    data = {
        'generation': generation,
        'population': population.tolist(),
        'fitness_values': fitness_values.tolist(),
        'best_individual': best_individual.tolist(),
        'best_fitness': best_fitness,
        'best_id': best_id,
        'sigma': es.sigma,
        'mean': es.mean.tolist(),
        'timestamp': datetime.now().isoformat()
    }

    with open(f"Experiments/{experiment_id}/evolution_data/generation_{generation}.pkl", 'wb') as f:
        pickle.dump(data, f)

def get_per_dimension_sigma(es):
    """Extract per-dimension step sizes from CMA-ES"""
    # Get the square root of diagonal elements of the covariance matrix
    # This gives you the effective standard deviation in each dimension
    C = es.C  # Covariance matrix
    sigma_per_dim = es.sigma * np.sqrt(np.diag(C))

    print(f"Per-dimension sigma:")
    print(f"  base_width: {sigma_per_dim[0]:.3f}")
    print(f"  lf1_length: {sigma_per_dim[1]:.3f}")
    print(f"  rf1_length: {sigma_per_dim[2]:.3f}")
    print(f"  lf2_length: {sigma_per_dim[3]:.3f}")
    print(f"  rf2_length: {sigma_per_dim[4]:.3f}")


    return sigma_per_dim

def cmaes_optimization(experiment_id):

    """Main CMA-ES optimization loop"""
    # Calculate total evaluations based on generations
    total_evaluations = LAMBDA * MAX_GENERATIONS

    print("=== Starting CMA-ES Optimization ===")
    print(f"Population size (lambda): {LAMBDA}")
    print(f"Initial sigma: {SIGMA0}")
    print(f"Max generations: {MAX_GENERATIONS}")
    print(f"Total evaluations: {total_evaluations}")
    print(f"Initial mean: {INITIAL_MEAN}")
    print(f"Bounds: {BOUNDS}")

    # Initialize CMA-ES
    es = cma.CMAEvolutionStrategy(INITIAL_MEAN, 1, {
        'popsize': LAMBDA,
        'bounds': [BOUNDS[:, 0].tolist(), BOUNDS[:, 1].tolist()],
        'maxfevals': total_evaluations,  # Set this high enough to not interfere
        'seed': 42,
        'verbose': 1,
        'CMA_stds': SIGMA0.tolist()
    })

    # Track best individual across all generations
    global_best_fitness = float('-inf')
    global_best_individual = None
    global_best_generation = 0
    global_best_id = 0

    generation = 0
    total_evaluation_count = 0

    # Evolution loop - run for exactly MAX_GENERATIONS complete generations
    while generation < MAX_GENERATIONS and not es.stop():
        generation += 1
        print(f"\n=== GENERATION {generation}/{MAX_GENERATIONS} ===")
        print(f"Current global sigma: {es.sigma:.3f}")
        sigma_per_dim = get_per_dimension_sigma(es)
        print(f"Current mean: {es.mean}")

        # Ask for new candidate solutions
        solutions = es.ask()

        # Add the mean as the first solution
        mean_solution = np.round(es.mean).astype(int)
        mean_solution = clip_to_bounds(mean_solution, BOUNDS)

        # Process the other solutions
        solutions = [np.round(arr).astype(int) for arr in solutions]
        solutions = [clip_to_bounds(sol, BOUNDS) for sol in solutions]

        # Replace the first solution with the mean
        solutions[0] = mean_solution

        print(f"Generation {generation} solutions:")
        for i, sol in enumerate(solutions):
            if i == 0:
                print(f"{sol} (mean)")
            else:
                print(sol)

        # Evaluate ALL solutions in this generation
        fitness_values = []

        print(f"Evaluating {len(solutions)} individuals in generation {generation}...")

        for i, solution in enumerate(solutions):
            print(f"  Individual {i + 1}/{len(solutions)}")

            # Evaluate this solution
            fitness = objective_function(solution, generation, i+1, experiment_id)
            fitness_values.append(fitness)

            # Update global best (remember fitness is negative in CMA-ES)
            actual_fitness = -fitness
            if actual_fitness > global_best_fitness:
                global_best_fitness = actual_fitness
                global_best_individual = solution
                global_best_generation = generation
                global_best_id = i+1
                print(f"    *** NEW GLOBAL BEST: {actual_fitness:.2f} ***")

            total_evaluation_count += 1

        # Tell CMA-ES the fitness values for this complete generation
        es.tell(solutions, fitness_values)

        # Print generation statistics
        actual_fitnesses = [-f for f in fitness_values]
        print(f"\nGeneration {generation} Complete:")
        print(f"  Best fitness: {max(actual_fitnesses):.2f}")
        print(f"  Average fitness: {np.mean(actual_fitnesses):.2f}")
        print(f"  Worst fitness: {min(actual_fitnesses):.2f}")
        print(f"  Std dev fitness: {np.std(actual_fitnesses):.2f}")
        print(f"  Total evaluations so far: {total_evaluation_count}")

        # Find best individual in this generation
        best_idx = np.argmax(actual_fitnesses)
        gen_best_individual = solutions[best_idx]
        gen_best_fitness = actual_fitnesses[best_idx]
        gen_best_id = best_idx

        print(f"  Best design this generation: {tuple(round(x, 0) for x in gen_best_individual)}")
        print(f"  Global best so far: {global_best_fitness:.2f} (Gen {global_best_generation})")

        # Save generation data
        save_generation_data(generation, np.array(solutions),
                             np.array(actual_fitnesses), gen_best_individual, gen_best_fitness, gen_best_id, es, experiment_id)

    # Final results
    print("\n" + "=" * 60)
    print("CMA-ES OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"Completed generations: {generation}")
    print(f"Total evaluations: {total_evaluation_count}")
    print(f"Global best fitness: {global_best_fitness:.2f}")
    print(f"Global best design: {tuple(round(x, 0) for x in global_best_individual)}")
    print(f"Found in generation: {global_best_generation}")
    print(f"Model ID: {global_best_id}")

    # Check if we completed all planned generations
    if generation == MAX_GENERATIONS:
        print(f"✓ Successfully completed all {MAX_GENERATIONS} generations")
    else:
        print(f"⚠ Stopped early after {generation} generations due to CMA-ES convergence")

    # Print CMA-ES termination reason if any
    stop_conditions = es.stop()
    if stop_conditions:
        print(f"\nCMA-ES termination conditions:")
        for condition, status in stop_conditions.items():
            if status:
                print(f"  {condition}: {status}")

    # Save final results
    final_results = {
        'global_best_fitness': global_best_fitness,
        'global_best_individual': global_best_individual.tolist(),
        'global_best_generation': global_best_generation,
        'global_best_id': global_best_id,
        'completed_generations': generation,
        'planned_generations': MAX_GENERATIONS,
        'total_evaluations': total_evaluation_count,
        'evaluations_per_generation': LAMBDA,
        'final_sigma': es.sigma,
        'final_mean': es.mean.tolist(),
        'termination_conditions': stop_conditions,
        'parameters': {
            'lambda': LAMBDA,
            'sigma0': SIGMA0,
            'max_generations': MAX_GENERATIONS,
            'bounds': BOUNDS.tolist()
        }
    }

    with open(f"Experiments/{experiment_id}/evolution_data/final_results_cmaes.pkl", 'wb') as f:
        pickle.dump(final_results, f)

    return global_best_individual, global_best_fitness, global_best_generation, global_best_id

def test_best_design(design_vector, generation, id, experiment_id):
    """Test the best design with visual rendering"""
    print(f"\n=== Testing Best Design Visually ===")
    rounded_design = tuple(round(x, 0) for x in design_vector)
    print(f"Design: {rounded_design}")

    # Load the trained policy
    model = PPO.load(f"Experiments/{experiment_id}/models/{shape_name}_Gen{generation}_ID_{id}/best_model")

    # Create a fresh env in human‐render mode
    test_env = DummyVecEnv([lambda: Environment(vertex, training=False, render_mode="human", design_vector=rounded_design)])
    stats_path = f"Experiments/{experiment_id}/normalise_stats/vecnormalize_stats_{shape_name}_Gen{generation}_ID_{id}.pkl"
    test_env = VecNormalize.load(stats_path, test_env)
    test_env.training = False

    # Run test episodes
    N = 1
    for ep in range(1, N + 1):
        obs = test_env.reset()
        done = False
        total_reward = 0.0
        print(f"Starting visual test episode {ep}")

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = test_env.step(action)
            total_reward += reward
            test_env.render()

        print(f"Episode {ep} finished with total reward {total_reward}")

    test_env.close()

def analyze_cmaes_results(experiment_id):
    """Analyze and visualize CMA-ES optimization results"""
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results_cmaes.pkl", 'rb') as f:
            results = pickle.load(f)

        print("\n=== CMA-ES Results Analysis ===")
        print(f"Best fitness achieved: {results['global_best_fitness']:.2f}")
        print(f"Best design: {tuple(round(x, 0) for x in results['global_best_individual'])}")
        print(f"Found in generation: {results['global_best_generation']}")
        print(f"Model ID: {results['global_best_id']}")
        print(f"Completed generations: {results['completed_generations']}/{results['planned_generations']}")
        print(f"Total evaluations used: {results['total_evaluations']}")
        print(f"Evaluations per generation: {results['evaluations_per_generation']}")
        print(f"Final sigma: {results['final_sigma']:.3f}")
        print(f"Final mean: {[round(x, 1) for x in results['final_mean']]}")

        # Load generation data for progression analysis
        generation_files = [f for f in os.listdir(f"Experiments/{experiment_id}/evolution_data") if
                            f.startswith("generation_") and f.endswith(".pkl")]
        generation_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

        if generation_files:
            print(f"\nOptimization progression:")
            print("Gen | Best Fitness | Avg Fitness | Sigma   | ID  | Mean Design")
            print("-" * 75)

            for gen_file in generation_files:
                with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                    gen_data = pickle.load(f)

                gen_num = gen_data['generation']
                best_fit = gen_data['best_fitness']
                best_id = gen_data.get('best_id', 'N/A')
                sigma = gen_data['sigma']
                mean_design = [round(x, 0) for x in gen_data['mean']]
                avg_fitness = np.mean(gen_data['fitness_values'])

                print(
                    f"{gen_num:3d} | {best_fit:11.2f} | {avg_fitness:11.2f} | {sigma:7.3f} | {best_id:3} | {mean_design}")

        # Print efficiency stats
        if 'completed_generations' in results and 'planned_generations' in results:
            efficiency = (results['completed_generations'] / results['planned_generations']) * 100
            print(f"\nEfficiency: {efficiency:.1f}% of planned generations completed")

    except FileNotFoundError:
        print("No CMA-ES results found. Run the optimization first.")

def load_and_test_best_model(experiment_id):
    """
    Load the best model from CMA-ES optimization and test it visually.
    This function can be run independently after optimization is complete.
    """
    try:
        # Load the final results
        with open(f"Experiments/{experiment_id}/evolution_data/final_results_cmaes.pkl", 'rb') as f:
            results = pickle.load(f)

        best_fitness = results['global_best_fitness']
        best_individual = np.array(results['global_best_individual'])
        best_generation = results['global_best_generation']
        best_id = results['global_best_id']

        print("=== Loading Best Model from CMA-ES Optimization ===")
        print(f"Best fitness: {best_fitness:.2f}")
        print(f"Best design: {tuple(round(x, 0) for x in best_individual)}")
        print(f"Found in generation: {best_generation}")
        print(f"Model ID: {best_id}")

        # Check if model files exist
        model_path = f"Experiments/{experiment_id}/models/{shape_name}_Gen{best_generation}_ID_{best_id}/best_model.zip"
        stats_path = f"Experiments/{experiment_id}/normalise_stats/vecnormalize_stats_{shape_name}_Gen{best_generation}_ID_{best_id}.pkl"

        if not os.path.exists(model_path):
            print(f"ERROR: Model file not found: {model_path}")
            return

        if not os.path.exists(stats_path):
            print(f"ERROR: Normalization stats file not found: {stats_path}")
            return

        print(f"Model path: {model_path}")
        print(f"Stats path: {stats_path}")

        # Test the best design
        test_best_design(best_individual, best_generation, best_id, experiment_id)

        return best_individual, best_fitness, best_generation, best_id

    except FileNotFoundError as e:
        print(f"ERROR: Could not load optimization results: {e}")
        print("Make sure you have run the CMA-ES optimization first.")
        return None
    except Exception as e:
        print(f"ERROR: Unexpected error loading best model: {e}")
        return None

def get_best_model_info(experiment_id):
    """
    Get information about the best model without running visual tests.
    Useful for checking results without opening rendering windows.
    """
    try:
        with open(f"Experiments/{experiment_id}/evolution_data/final_results_cmaes.pkl", 'rb') as f:
            results = pickle.load(f)

        best_info = {
            'fitness': results['global_best_fitness'],
            'design': tuple(round(x, 0) for x in results['global_best_individual']),
            'generation': results['global_best_generation'],
            'id': results['global_best_id'],
            'completed_generations': results['completed_generations'],
            'planned_generations': results['planned_generations'],
            'model_path': f"Experiments/{experiment_id}/models/{shape_name}_Gen{results['global_best_generation']}_ID_{results['global_best_id']}/best_model.zip",
            'stats_path': f"Experiments/{experiment_id}/normalise_stats/vecnormalize_stats_{shape_name}_Gen{results['global_best_generation']}_ID_{results['global_best_id']}.pkl"
        }

        return best_info

    except FileNotFoundError:
        print("No CMA-ES results found. Run optimization first.")
        return None

def get_next_experiment_id():
    """
    Get the next experiment ID based on existing directories.
    This assumes directories are named as 'Experiments/{id}'.
    """
    if not os.path.exists("Experiments"):
        os.makedirs("Experiments")
        return 1

    existing_ids = [int(f) for f in os.listdir("Experiments")]
    return max(existing_ids, default=0) + 1

if __name__ == "__main__":
    # Choose what to run:
    # Option 10: Run full CMA-ES optimization
    # Option 2: Load and test best model after optimization
    # Option 3: Just get best model info without running anything

    OPTION = 1  # Change this to 10, 2, or 3 as needed

    if OPTION == 1:
        # Run full CMA-ES optimization
        experiment_id = get_next_experiment_id()
        best_design, best_fitness, best_generation, best_id = cmaes_optimization(experiment_id)
        analyze_cmaes_results(experiment_id)
    elif OPTION == 2:
        # Option 2: Load and test best model from most recent experiment
        experiment_id = get_next_experiment_id() - 1
        load_and_test_best_model(experiment_id)
    elif OPTION == 3:
        # Option 3: Just get best model info from most recent experiment
        experiment_id = get_next_experiment_id() - 1
        info = get_best_model_info(experiment_id)
        if info:
            print(f"Best design: {info['design']}")
            print(f"Best fitness: {info['fitness']:.2f}")
            print(f"Completed: {info['completed_generations']}/{info['planned_generations']} generations")
            print(f"Model path: {info['model_path']}")
            print(f"Stats path: {info['stats_path']}")
            print()

        analyze_cmaes_results(experiment_id)

    elif OPTION == 4:
        # Option 4: Analyze and visualize best result from each generation
        experiment_id = get_next_experiment_id() - 1

        files = os.listdir(f"Experiments/{experiment_id}/evolution_data")
        files_sorted = natsorted(files)

        for f in files_sorted:
            if f.startswith("generation_") and f.endswith(".pkl"):

                with open(f"Experiments/{experiment_id}/evolution_data/{f}", 'rb') as file:
                    data = pickle.load(file)

                best_fitness = data['best_fitness']
                best_individual = tuple(data['best_individual'])
                generation = data['generation']
                best_id = data['best_id'] + 1

                print("\n" + "=" * 50)
                print(f"=== Best model from Generation {generation} ===")
                print(f"Best fitness: {best_fitness:.2f}")
                print(f"Best design: {best_individual}")
                print(f"Model ID: {best_id}")

                # Test the best design
                test_best_design(best_individual, generation, best_id, experiment_id)












