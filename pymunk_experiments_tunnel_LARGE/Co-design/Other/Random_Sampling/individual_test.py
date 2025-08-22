from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pymunk_experiments_tunnel_LARGE.RL.environment import Environment
import os
import numpy as np


def test_design(vertex, models_dir, design_vector, sample_size, design_id, experiment_id):
    # Load best model and do final evaluation
    best_model = PPO.load(f"{models_dir}/best_model")

    # Final evaluation
    test_env = DummyVecEnv(
        [lambda: Environment(vertex, training=False, render_mode='human', design_vector=design_vector)])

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
            test_env.render() if ep == N_EVAL - 1 else None

            if info[0].get('success', False):
                success_count += 1

        returns.append(total_reward)

    fitness = np.mean(returns)
    success_rate = success_count / N_EVAL

    test_env.close()

    print(f"  ✅ Fitness: {fitness:.2f}, Success rate: {success_rate:.2f}")


vertex = [(-30, -30), (30, -30), (0, 30)]
experiment_id = 1
sample_size = 10
design_id = 7
models_dir = f"Experiments/{experiment_id}/models/n{sample_size}_design_{design_id}"

design_vector = (205, 204, 152, 203, 100, 9, 17, 12, 10, 103, 100, 103, 106, 416, 669)

test_design(vertex, models_dir, design_vector, sample_size, design_id, experiment_id)


