

from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO

from pymunk_experiments_scoop_LARGE.RL.environment import Environment

vertex= None

def test_best_design(design_vector, generation, id, experiment_id):
    """Test the best design with visual rendering"""
    print(f"\n=== Testing Best Design Visually ===")
    rounded_design = tuple(round(x, 0) for x in design_vector)
    print(f"Design: {rounded_design}")

    # Load the trained policy
    model = PPO.load(f"Experiments/{experiment_id}/models/design_{id}_gen{generation}/best_model")

    # Create a fresh env in human‐render mode
    test_env = DummyVecEnv(
        [lambda: Environment(vertex, training=False, render_mode="human", design_vector=rounded_design)])
    stats_path = f"Experiments/{experiment_id}/normalise_stats/design_{id}_gen{generation}.pkl"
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

test_best_design(design_vector=(332, 321, 254, 287, 12, 17, 23, 21, 6, 87), generation=8, id=86, experiment_id='Baseline/1')


