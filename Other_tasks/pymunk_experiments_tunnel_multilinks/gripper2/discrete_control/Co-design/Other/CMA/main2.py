from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from Other_tasks.pymunk_experiments_tunnel_multilinks.gripper2.discrete_control.RL.environment import Environment
import numpy as np
import pickle
import os
from datetime import datetime
import cma
from natsort import natsorted
import matplotlib.pyplot as plt

shape_name, vertex = "Equi Triangle", [(-30, -30), (30, -30), (0, 30)]  # "Wide_rectangle", [(-150, -30), (150, -30), (150, 30), (-150, 30)],  "Square", [(-30, -30), (30, -30), (30, 30), (-30, 30)] #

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

    # Stop training if no model improvement after 1 evaluations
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
        eval_freq=6250,  # 8 * 6250 = 50,000 steps
        deterministic=True,
        render=False,
        verbose=0,
        callback_after_eval=stop_callback
    )

    # Make callback to run 1 episode every eval_freq steps
    eval_callback = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=10000000, render=False, verbose=0,
                                 deterministic=True)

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

    model.learn(total_timesteps=1500000, callback=[eval_callback, best_ckpt])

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

    model = PPO.load(f"Experiments/{experiment_id}/models/{shape_name}_Gen{sim_gen}_ID_{sim_id}/best_model",
                     env=train_env, tensorboard_log=f"Experiments/{experiment_id}/ppo_gripper_tensorboard/")

    model.learning_rate = 1e-3

    # Env for saving best model
    eval_env = DummyVecEnv([make_env(vertex, 0, design_vector, render=True)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    # Copy the observation normalization stats from the training env to the eval env
    eval_env.obs_rms = train_env.obs_rms

    # Stop training if no model improvement after 1 evaluations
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

    # Make callback to run 1 episode every eval_freq steps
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
                most_similar_id = i + 1  # IDs are 1-indexed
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
    test_env = DummyVecEnv(
        [lambda: Environment(vertex, training=False, render_mode="human", design_vector=design_vector)])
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
            test_env.render() if ep == 0 else None

            if info[0].get('success', False):
                success_count += 1

        returns.append(total_reward)

    avg_return = np.mean(returns)
    success_rate = success_count / N

    # Fitness function: combine average return and success rate
    fitness = avg_return #* (0.1 + success_rate)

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

def save_generation_data(generation, population, fitness_values, best_individual, best_fitness, best_id, es,
                         experiment_id, trained_indices, total_trained_so_far):
    """Save generation data to file with enhanced information for plotting"""
    os.makedirs(f"Experiments/{experiment_id}/evolution_data", exist_ok=True)

    # Calculate statistics for this generation
    mean_fitness = np.mean(fitness_values)
    std_fitness = np.std(fitness_values)

    # Get per-dimension sigma
    C = es.C  # Covariance matrix
    sigma_per_dim = es.sigma * np.sqrt(np.diag(C))

    data = {
        'generation': generation,
        'population': population.tolist(),
        'fitness_values': fitness_values.tolist(),
        'best_individual': best_individual.tolist(),
        'best_fitness': best_fitness,
        'best_id': best_id,
        'mean_fitness': mean_fitness,
        'std_fitness': std_fitness,
        'sigma': es.sigma,
        'cmaes_sigma': es.sigma,  # For compatibility with analysis function
        'sigma_per_dim': sigma_per_dim.tolist(),
        'mean': es.mean.tolist(),
        'mean_design': es.mean.tolist(),  # For compatibility with analysis function
        'trained_indices': trained_indices,
        'total_designs_trained': total_trained_so_far,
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

    # Scale back to original parameter space using the initial SIGMA0 values
    # CMA-ES scales the initial sigmas, so we need to scale back using SIGMA0
    sigma_original_scale = sigma_per_dim * SIGMA0

    print(f"Per-dimension sigma (original scale):")
    print(f"  base_width: {sigma_original_scale[0]:.1f}")
    print(f"  lf1_length: {sigma_original_scale[1]:.1f}")
    print(f"  rf1_length: {sigma_original_scale[2]:.1f}")
    print(f"  lf2_length: {sigma_original_scale[3]:.1f}")
    print(f"  rf2_length: {sigma_original_scale[4]:.1f}")

    return sigma_original_scale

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

    # Track all trained designs for final results
    trained_designs = {}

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
        trained_indices = list(range(len(solutions)))  # All individuals are trained

        print(f"Evaluating {len(solutions)} individuals in generation {generation}...")

        for i, solution in enumerate(solutions):
            print(f"  Individual {i + 1}/{len(solutions)}")

            # Evaluate this solution
            fitness = objective_function(solution, generation, i + 1, experiment_id)
            fitness_values.append(fitness)

            # Store trained design info
            design_key = tuple(solution)
            trained_designs[design_key] = {
                'fitness': -fitness,  # Convert back to positive
                'generation': generation,
                'model_path': f"Experiments/{experiment_id}/models/{shape_name}_Gen{generation}_ID_{i + 1}/best_model",
                'stats_path': f"Experiments/{experiment_id}/normalise_stats/vecnormalize_stats_{shape_name}_Gen{generation}_ID_{i + 1}.pkl"
            }

            # Update global best (remember fitness is negative in CMA-ES)
            actual_fitness = -fitness
            if actual_fitness > global_best_fitness:
                global_best_fitness = actual_fitness
                global_best_individual = solution
                global_best_generation = generation
                global_best_id = i + 1
                print(f"    *** NEW GLOBAL BEST: {actual_fitness:.2f} ***")

            total_evaluation_count += 1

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

        # Save generation data with enhanced information
        save_generation_data(generation, np.array(solutions),
                             np.array(actual_fitnesses), gen_best_individual, gen_best_fitness, gen_best_id, es,
                             experiment_id, trained_indices, total_evaluation_count)

        # Tell CMA-ES the fitness values for this complete generation
        es.tell(solutions, fitness_values)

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

    # Save final results with enhanced data
    final_results = {
        'best_design': global_best_individual.tolist(),
        'best_fitness': global_best_fitness,
        'best_generation': global_best_generation,
        'total_designs_trained': len(trained_designs),
        'final_mean_design': es.mean.tolist(),
        'final_sigma': es.sigma,
        'trained_designs': trained_designs,
        'global_best_fitness': global_best_fitness,
        'global_best_individual': global_best_individual.tolist(),
        'global_best_generation': global_best_generation,
        'global_best_id': global_best_id,
        'completed_generations': generation,
        'planned_generations': MAX_GENERATIONS,
        'total_evaluations': total_evaluation_count,
        'evaluations_per_generation': LAMBDA,
        'final_mean': es.mean.tolist(),
        'termination_conditions': stop_conditions,
        'parameters': {
            'lambda': LAMBDA,
            'sigma0': SIGMA0,
            'max_generations': MAX_GENERATIONS,
            'bounds': BOUNDS.tolist()
        }
    }

    # Save with both naming conventions for compatibility
    with open(f"Experiments/{experiment_id}/evolution_data/final_results_cmaes.pkl", 'wb') as f:
        pickle.dump(final_results, f)

    with open(f"Experiments/{experiment_id}/evolution_data/final_results.pkl", 'wb') as f:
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
    test_env = DummyVecEnv(
        [lambda: Environment(vertex, training=False, render_mode="human", design_vector=rounded_design)])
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
    """Analyze and visualize CMA-ES optimization results with comprehensive plots"""
    try:
        # # Load final results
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
        # trained_designs.sort(key=lambda x: x[1], reverse=True)
        #
        # for i, (design, fitness, gen) in enumerate(trained_designs):
        #     print(f"  {i + 1}. {tuple(int(x) for x in design)} | Fitness: {fitness:.2f} | Gen: {gen}")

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

            for gen_file in generation_files:
                with open(f"Experiments/{experiment_id}/evolution_data/{gen_file}", 'rb') as f:
                    gen_data = pickle.load(f)

                gen_num = gen_data['generation']
                generations.append(gen_num)

                mean_design = gen_data.get('mean_design', [0] * 5)
                best_fitness = gen_data.get('best_fitness', 0)
                mean_fitness = gen_data.get('mean_fitness', 0)
                std_fitness = gen_data.get('std_fitness', 0)
                sigma = gen_data.get('cmaes_sigma', gen_data.get('sigma', 0))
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

                # Plot 1: Fitness evolution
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

                # Call the design evolution plotting function
                plot_design_evolution(experiment_id=experiment_id, steps_before_screenshot=100,
                                      save_individual_frames=False)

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

    for gen_file in generation_files:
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
                    duration=1000,  # 1 second per frame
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

    existing_ids = [int(f) for f in os.listdir("Experiments") if f.isdigit()]
    return max(existing_ids, default=0) + 1


if __name__ == "__main__":
    # Choose what to run:
    # Option 1: Run full CMA-ES optimization
    # Option 2: Load and test best model after optimization
    # Option 3: Just get best model info without running anything
    # Option 4: Analyze and visualize best result from each generation

    OPTION = 4 # Change this to 1, 2, 3, or 4 as needed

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