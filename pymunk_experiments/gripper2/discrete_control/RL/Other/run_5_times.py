from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from environment import make_env, CustomLoggingCallback, Environment
import numpy as np
import os

vertex = [(-30, -30), (30, -30), (30, 30), (-30, 30)]

class SaveBestWithStats(EvalCallback):
    def __init__(self, *args, number, vecnormalize, **kwargs):
        super().__init__(*args, **kwargs)
        self.vecnormalize = vecnormalize  # the training wrapper
        self.number = number  # used for saving the best model

    def _on_step(self) -> bool:
        # run the usual evaluation logic
        old_reward = self.best_mean_reward
        continue_training = super()._on_step()

        if not os.path.exists("5_runs/normalise_stats"):
            os.makedirs("5_runs/normalise_stats", exist_ok=True)

        if self.best_mean_reward > old_reward:  # new best just saved
            self.vecnormalize.save(f"5_runs/normalise_stats/vecnormalize_stats_best_{self.number}.pkl")

        return continue_training

def train_model(i):
    N_ENVS = 8  # Number of parallel environments

    # This determines the shape of the object to be picked up. If empty, a ball is created with radius 30

    # Define the policy network architecture
    policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}

    # Training envs (headless, parallel)
    train_env = SubprocVecEnv([make_env(vertex, i) for i in range(N_ENVS)], start_method="spawn")
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False)

    # Env for saving best model
    eval_env = DummyVecEnv([make_env(vertex, 0, render=True)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    # Copy the observation normalization stats from the training env to the eval env
    eval_env.obs_rms = train_env.obs_rms

    best_ckpt = SaveBestWithStats(
        eval_env,
        number=i,
        vecnormalize=train_env,
        best_model_save_path=f"5_runs/models/ppo_pymunk_gripper_best{i}",
        n_eval_episodes=5,
        eval_freq=20_000,
        deterministic=True,
        render=False,
        verbose=0,
    )

    # Make callback to run 10 episode every eval_freq steps
    eval_callback = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=10000000, render=True, verbose=0,
                                 deterministic=True)

    # Instantiate PPO on the train_env, pass the callback to learn()
    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=256,  # 256 × 8 = 2048 steps / update
        batch_size=256,  # must divide N_ENVS × N_STEPS
        verbose=0,
        tensorboard_log="5_runs/ppo_gripper_tensorboard/",
        policy_kwargs=policy_kwargs,
        ent_coef=0.05,
        learning_rate=1e-3,
    )

    custom_logger = CustomLoggingCallback()

    model.learn(total_timesteps=3000000, callback=[eval_callback, best_ckpt, custom_logger])

    print("Training complete and model saved")

    train_env.close()
    eval_env.close()

def evaluate_model(i):
    # 1Load the trained policy
    model = PPO.load(f"5_runs/models/ppo_pymunk_gripper_best{i}/best_model")

    # Create a fresh env in human‐render mode
    test_env = DummyVecEnv([lambda: Environment(vertex, training=False, render_mode="human")])
    test_env = VecNormalize.load(f"5_runs/normalise_stats/vecnormalize_stats_best_{i}.pkl", test_env)
    test_env.training = False  # freeze stats, use them consistently

    # Run N test episodes
    N = 10
    returns = []
    shape_successes = 0
    for ep in range(1, N + 1):
        obs = test_env.reset()
        done = False
        total_reward = 0.0
        print(f"Starting test episode {ep}")
        while not done:
            # deterministic=True for consistent playback
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = test_env.step(action)
            total_reward += reward
            test_env.render() if ep == N else None
            if info[0]['success']:
                shape_successes += 1
        print(f"Episode {ep} finished with total reward {total_reward}")
        returns.append(total_reward)

    success_rate = shape_successes / N

    return np.mean(returns), success_rate

if __name__ == "__main__":

    returns = []

    for i in range(5):
        print(f"Run {i + 1} of 5")

        train_model(i+1)
        avg_return, success_rate = evaluate_model(i+1)

        print(f"Average return for run {i + 1}: {avg_return}")
        print(f"Success rate for run {i + 1}: {success_rate}")

        returns.append(avg_return)

    print("Returns for each run:", returns)
    print("Average returns over 5 runs:", np.mean(returns))
    print("Standard deviation of returns:", np.std(returns))




