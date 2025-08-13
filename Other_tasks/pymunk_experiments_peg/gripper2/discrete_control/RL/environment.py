# Update

import numpy as np
import pygame
import pymunk
import os

import time
import psutil

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from Other_tasks.pymunk_experiments_peg.grippers import Gripper2
from Other_tasks.pymunk_experiments_peg.objects import Ball, Floor, Poly, Walls
from Other_tasks.pymunk_experiments_peg import objects, grippers


class Environment(gym.Env):

    def __init__(self, vertex, training=True, render_mode=None, design_vector=(350.0, 3)):

        self.render_mode = render_mode

        pygame.init()
        self.surface = pygame.Surface((800, 800))
        self.clock = pygame.time.Clock()
        self.space = pymunk.Space()
        self.space.gravity = (0, -1000)  # gravity
        self.FPS = 200

        # Quick HACK for display. Should refactor main
        objects.display = self.surface
        grippers.display = self.surface

        # Define objects in the environment
        self.gripper = Gripper2(self.space, design_vector)
        self.floor = Floor(self.space, 20)
        self.walls = Walls(self.space)
        self.design_vector = design_vector
        self.links = design_vector[1]

        # Define action space - variable based on number of links
        # 4 movement actions + 2 actions per finger + 10 do nothing
        self.action_space = spaces.Discrete(2 * self.links + 1)

        # Define observation space - variable based on number of links
        obs_dim = 5 + 3 * self.links
        high = np.array([np.inf] * obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        # Other simulation parameters
        self.pickup_height = 600
        self.max_steps = 2500
        self.current_step = 0
        self.training = training

    def reset(self, seed=None, options=None):

        # comply with Gym API: accept seed and options
        super().reset(seed=seed)

        # Remove objects from the space
        for obj in self.space.bodies + self.space.shapes + self.space.constraints:
            self.space.remove(obj)

        # Recreate the objects
        self.gripper = Gripper2(self.space, self.design_vector)
        self.floor = Floor(self.space, radius=20)
        self.walls = Walls(self.space)

        self.current_step = 0

        # initial observation and info
        obs = self.get_observation()
        info = {}
        return obs, info

    def step(self, action):
        if self.current_step % 5 == 0:
            pygame.event.pump()

        rotation = 0.005

        if action < 2 * self.links:  # Finger actions
            # Calculate which finger and which direction
            finger_idx = action // 2  # Which finger (0, 10, 2, ...)
            direction = action % 2  # 0 = one direction, 10 = other direction

            # print(f"Action: {action}, Finger: {finger_idx}, Direction: {'Open' if direction == 0 else 'Close'}")

            # Get the appropriate finger body
            if finger_idx < len(self.gripper.left_fingers):
                if direction == 0:
                    self.gripper.left_fingers[finger_idx].body.angle += rotation
                else:
                    self.gripper.left_fingers[finger_idx].body.angle -= rotation
        else:  # Do nothing action
            pass

        # Step the simulation (no gripper movement)
        self.space.step(1 / self.FPS)
        self.current_step += 1

        # Get the observation
        observation = self.get_observation()

        # Get the reward
        reward, done, success = self.get_reward(observation)

        truncated = False
        info = {'success': success}

        return observation, reward, done, truncated, info

    def get_observation(self):

        base = self.gripper.base.body

        # Get all left finger bodies
        finger_bodies = [f.body for f in self.gripper.left_fingers]

        # Finger Angles and angular velocities (only left fingers)
        finger_feats = []
        for finger_body in finger_bodies:
            finger_feats.extend([np.cos(finger_body.angle), np.sin(finger_body.angle), finger_body.angular_velocity])

        # Get fingertip position and velocity (assuming last finger is the tip)
        tip_finger = self.gripper.left_fingers[-1]
        tip = tip_finger.body.local_to_world(tip_finger.shape.b)
        tip_vel = tip_finger.body.velocity

        floor_y = self.floor.shape.a[1] + self.floor.shape.radius
        tip_floor = tip.y - floor_y

        obs = np.array([tip_floor,
                        tip.x, tip.y,
                        tip_vel.x, tip_vel.y,
                        *finger_feats,
                        ], dtype=np.float32)

        return obs

    def get_reward(self, obs):
        # Get the fingertip world position
        tip_finger = self.gripper.left_fingers[-1]
        tip = tip_finger.body.local_to_world(tip_finger.shape.b)
        start_height = self.design_vector[0] * self.design_vector[1]

        # Peg parameters
        left_peg_x = self.walls.left_peg.shape.a[0]
        right_peg_x = self.walls.right_peg.shape.a[0]
        target_x = (left_peg_x + right_peg_x) / 2  # 125
        peg_bottom_y = 50

        # Term 10: Guide to top gap between pegs (entry point)
        x_dist_to_gap = abs(tip.x - target_x)
        r1 = 10 * np.exp(-x_dist_to_gap / 500)

        # Term 2: Guide to bottom of peg
        y_dist_to_bottom = abs(tip.y - peg_bottom_y)
        r2 = 35 * np.exp(-y_dist_to_bottom / start_height)

        # Term 3: Reward for vertical alignment
        angle = abs(tip_finger.body.angle - 3)
        vertical_reward = 10 * np.exp(-angle * 0.5)
        r3 = vertical_reward

        reward = r1 + r2 + r3

        print(f'reward terms: r1={r1:.2f}, r2={r2:.2f}, r3={r3:.2f}')

        # Check collisions for all left fingers
        collision_penalty = 0
        done = False

        for i, finger in enumerate(self.gripper.left_fingers):
            # Collision with floor
            if finger.shape.shapes_collide(self.floor.shape).points:
                collision_penalty += 1
                done = True
            # Collision with pegs
            if finger.shape.shapes_collide(self.walls.left_peg.shape).points:
                collision_penalty += 1
                # done = True
            if finger.shape.shapes_collide(self.walls.right_peg.shape).points:
                collision_penalty += 1
                # done = True

            # if 0 < i:
            #     diff = self.gripper.left_fingers[i].body.angle - self.gripper.left_fingers[i-10].body.angle
            #     if diff < - 10.6 or diff > 10.6:
            #         collision_penalty += 10
            #         done = True

        reward -= collision_penalty

        success = False

        # Success condition: end link touches floor between the pegs
        if tip_finger.shape.shapes_collide(self.floor.shape).points:
            if left_peg_x <= tip.x <= right_peg_x:  # Between the pegs
                success = True
                done = True
                reward += 100  # Bonus for success

        # Episode termination if max steps reached
        if self.current_step >= self.max_steps:
            done = True

        return reward, done, success

    def render(self, mode="human"):

        # draw physics into your off-screen self.surface
        self.surface.fill((255, 255, 255))
        # self.object.draw()
        self.floor.draw()
        self.gripper.draw()
        self.walls.draw()

        if mode == "human":
            # first time only, open the OS window
            if not hasattr(self, "_window"):
                pygame.display.init()
                self._window = pygame.display.set_mode((800, 800))
            # pump to not fill up memory
            pygame.event.pump()
            # blit & flip
            self._window.blit(self.surface, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.FPS)
        return self.surface

    def close(self):
        pygame.quit()


if __name__ == "__main__":

    N_ENVS = 8  # Number of parallel environments
    T = 2048
    N_MINIBATCHES = 4  # Number of minibatches per update

    n_steps = T // N_ENVS  # Number of steps per environment per update
    buffer_size = n_steps * N_ENVS
    batch_size = buffer_size // N_MINIBATCHES

    # This determines the shape of the object to be picked up. If empty, a ball is created with radius 30
    vertex = [(-30, -30), (30, -30), (0, 30)]  # [(-30, -30), (-30, 30), (30, -30), (30, 30)]

    # Define the policy network architecture
    policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}


    def make_env(vertex, rank, render=False):
        """
        Factory that creates a *fresh* environment in its own process.
        `rank` is only used if you want per‑worker seeding or logging.
        """

        print(f"Creating environment {rank}")

        def _init():
            env = Environment(vertex, training=True, render_mode="human" if render else None)
            env = Monitor(env)  # keeps episode stats
            return env

        return _init


    class SaveBestWithStats(EvalCallback):
        def __init__(self, *args, vecnormalize, **kwargs):
            super().__init__(*args, **kwargs)
            self.vecnormalize = vecnormalize  # the training wrapper

        def _on_step(self) -> bool:
            # run the usual evaluation logic
            old_reward = self.best_mean_reward
            continue_training = super()._on_step()

            if self.best_mean_reward > old_reward:  # new best just saved
                # Create the directory if it doesn't exist
                if not os.path.exists("normalise_stats"):
                    os.makedirs("normalise_stats")
                self.vecnormalize.save(f"normalise_stats/vecnormalize_stats_best.pkl")

            return continue_training


    # Training envs (headless, parallel)
    train_env = SubprocVecEnv([make_env(vertex, i) for i in range(N_ENVS)], start_method='spawn')
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False)

    # Env for saving best model
    eval_env_fast = DummyVecEnv([make_env(vertex, 0, render=False)])
    eval_env_fast = VecNormalize(eval_env_fast, norm_obs=True, norm_reward=False, training=False)
    eval_env_fast.obs_rms = train_env.obs_rms

    best_ckpt = SaveBestWithStats(
        eval_env_fast,
        vecnormalize=train_env,
        best_model_save_path=f"models/ppo_pymunk_gripper_best",
        n_eval_episodes=5,
        eval_freq=10000,
        deterministic=True,
        render=False,
        verbose=0,
    )

    # Evaluation env (still a single window so you can watch)
    eval_env = DummyVecEnv([make_env(vertex, 0, render=True)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    eval_env.obs_rms = train_env.obs_rms  # share running stats

    # Make callback to run 10 episode every eval_freq steps
    eval_callback = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=100000, render=True, verbose=0,
                                 deterministic=False)

    # Instantiate PPO on the train_env, pass the callback to learn()
    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=n_steps,
        batch_size=batch_size,
        verbose=0,
        tensorboard_log="./ppo_gripper_tensorboard/",
        policy_kwargs=policy_kwargs,
        ent_coef=0.05,
        learning_rate=1e-3,
    )

    start_time = time.time()

    model.learn(total_timesteps=3000000, callback=[eval_callback, best_ckpt])

    duration = time.time() - start_time

    cpu_percent = psutil.cpu_percent()
    memory_percent = psutil.virtual_memory().percent
    print(f"50k steps took {duration:.1f}s, CPU: {cpu_percent}%, RAM: {memory_percent}%")

    print("Training complete and model saved")

    train_env.close()
    eval_env.close()

# tensorboard --logdir ./ppo_gripper_tensorboard/