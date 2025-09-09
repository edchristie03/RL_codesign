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

from pymunk_experiments_tunnel_LARGE.grippers import Gripper2
from pymunk_experiments_tunnel_LARGE.objects import Ball, Floor, Poly, Walls
from pymunk_experiments_tunnel_LARGE import objects, grippers

class Environment(gym.Env):

    def __init__(self, vertex, training=True, render_mode=None, design_vector=(400, 100, 100, 100, 100, 4, 4, 4, 4, 70, 70, 70, 70, 500, 500)):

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
        self.vertex = vertex
        self.design_vector = design_vector

        if self.vertex:
            self.object = Poly(self.space, self.vertex)
        else:
            self.object = Ball(self.space, 30)

        # Define action space
        self.action_space = spaces.Discrete(13)

        # Define 8D (continuous) observation space
        high = np.array([np.inf] * 29, dtype=np.float32)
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

        if self.vertex:
            self.object = Poly(self.space, self.vertex)
        else:
            self.object = Ball(self.space, 30)

        self.current_step = 0

        # initial observation and info
        obs = self.get_observation()
        info = {}
        return obs, info

    def step(self, action):

        if self.current_step % 5 == 0:
            pygame.event.pump()

        dx = dy = 0
        rotation1 = self.gripper.finger1_rotation_size
        rotation2 = self.gripper.finger2_rotation_size
        rotation3 = self.gripper.finger3_rotation_size
        rotation4 = self.gripper.finger4_rotation_size

        if action == 0:  # Move left
            dx = - self.gripper.x_action
        elif action == 1:  # Move right
            dx = self.gripper.x_action
        elif action == 2:  # Move up
            dy = self.gripper.y_action
        elif action == 3:  # Move down
            dy = - self.gripper.y_action
        elif action == 4:  # Rotate finger 1 counterclockwise
            self.gripper.fingers[0].body.angle -= rotation1
        elif action == 5:  # Rotate finger 1 clockwise
            self.gripper.fingers[0].body.angle += rotation1
        elif action == 6:  # Rotate finger 2 counterclockwise
            self.gripper.fingers[1].body.angle -= rotation2
        elif action == 7:  # Rotate finger 2 clockwise
            self.gripper.fingers[1].body.angle += rotation2
        elif action == 8:  # Rotate finger 3 counterclockwise
            self.gripper.fingers[2].body.angle -= rotation3
        elif action == 9:  # Rotate finger 3 clockwise
            self.gripper.fingers[2].body.angle += rotation3
        elif action == 10:  # Rotate finger 4 counterclockwise
            self.gripper.fingers[3].body.angle -= rotation4
        elif action == 11:  # Rotate finger 4 clockwise
            self.gripper.fingers[3].body.angle += rotation4
        elif action == 12:  # Do nothing
            None

        # Apply the action to the gripper arm
        self.gripper.arm.body.velocity = (dx, dy)

        # Step the simulation
        self.space.step(1/self.FPS)
        self.current_step += 1

        # Get the observation
        observation = self.get_observation()

        # Get the reward
        reward, done, success = self.get_reward(observation)

        self.gripper.arm.body.velocity = (0, 0)

        truncated = False
        info = {'success': success}

        return observation, reward, done, truncated, info

    def get_observation(self):
        base = self.gripper.base.body
        obj = self.object.body

        # Object relative to base
        rel_obj_pos = obj.position - base.position
        rel_obj_vel = obj.velocity - base.velocity

        # Object orientation
        obj_orient = (np.cos(obj.angle), np.sin(obj.angle))

        # Finger Angles and angular velocities for all 4 finger segments
        finger_feats = []
        for finger in self.gripper.fingers:  # 4 finger segments
            finger_feats.extend([np.cos(finger.body.angle), np.sin(finger.body.angle), finger.body.angular_velocity])

        # Get the tip of the finger chain (end of the last finger segment)
        finger_tip = self.gripper.fingers[-1].body.local_to_world(self.gripper.fingers[-1].shape.b)
        finger_tip_rel = finger_tip - obj.position

        # Get the base attachment point (start of finger chain)
        finger_base = self.gripper.fingers[0].body.local_to_world(self.gripper.fingers[0].shape.a)
        finger_base_rel = finger_base - obj.position

        # Calculate "gap" as distance from finger tip to action point
        action_point = pymunk.Vec2d(self.gripper.x_action, self.gripper.y_action)
        gap = np.linalg.norm(finger_tip - action_point) / 200

        # Floor distances
        floor_y = self.floor.shape.a[1] + self.floor.shape.radius  # floor y-coordinate
        finger_tip_floor = finger_tip.y - floor_y
        finger_base_floor = finger_base.y - floor_y

        # Touch detection - check if any finger segment is touching the object
        touch = 0.0
        for finger in self.gripper.fingers:
            if finger.shape.shapes_collide(self.object.shape).points:
                touch = 1.0
                break

        obs = np.array([
            finger_tip_floor, finger_base_floor,  # finger positions relative to floor
            obj.position.x, obj.position.y,  # object absolute position
            rel_obj_pos.x, rel_obj_pos.y,  # object position relative to base
            rel_obj_vel.x, rel_obj_vel.y,  # object velocity relative to base
            *finger_feats,  # 12 values (4 fingers × 3 features each)
            finger_tip_rel.x, finger_tip_rel.y,  # finger tip relative to object
            finger_base_rel.x, finger_base_rel.y,  # finger base relative to object
            gap,  # distance from tip to action point
            touch, touch,  # touch detection (duplicated for compatibility)
            obj_orient[0], obj_orient[1],  # object orientation
        ], dtype=np.float32)

        return obs

    def get_reward(self, obs):

        # Get the fingertip world position (end of the finger chain):
        finger_tip = self.gripper.fingers[-1].body.local_to_world(self.gripper.fingers[-1].shape.b)

        # Query distance to surface (positive outside, negative if inside)
        tip_query = self.object.shape.point_query(finger_tip)

        # Get the unsigned distance (clamp negative to zero if you only care about outside)
        tip_surf_dist = max(tip_query.distance, 0.0)

        # Reward for distance to surface
        r1 = 10 if tip_surf_dist < 10 else 10 - 10 * np.tanh((tip_surf_dist - 10) / 100)

        # Reward based on distance of object to the right
        r6 = (self.object.body.position.x - 100) / 70

        r6 = max(0, r6)
        r6 = min(10, r6)

        reward = (r1 + r6)

        # Penalty for any finger segment touching floor
        floor_penalties = 0.0
        for finger in self.gripper.fingers:
            if finger.shape.shapes_collide(self.floor.shape).points:
                floor_penalties += 3.0

        # Penalty for any finger segment touching tunnel
        tunnel_penalties = 0.0
        for finger in self.gripper.fingers:
            if finger.shape.shapes_collide(self.walls.block.shape).points:
                tunnel_penalties += 3.0

        # Penalty for any finger segment touching walls
        wall_penalties = 0.0
        for finger in self.gripper.fingers:
            if finger.shape.shapes_collide(self.walls.wall1.shape).points:
                wall_penalties += 3.0

        total_penalties = floor_penalties + tunnel_penalties + wall_penalties
        reward -= total_penalties

        done = False
        success = False

        # Episode termination if max steps reached
        if self.current_step >= self.max_steps:
            done = True
            # Reward based on success
            if self.object.body.position.x > self.pickup_height:
                success = True
                # print("Success!")

        # Episode termination if any finger touches floor or walls
        if total_penalties > 0:
            done = True
            # print("Failed due to touching floor or walls")

        return reward, done, success

    def render(self, mode="human"):

        # draw physics into your off-screen self.surface
        self.surface.fill((255, 255, 255))
        self.object.draw()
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
    vertex = [(-30, -30), (30, -30), (0, 30)] # [(-30, -30), (-30, 30), (30, -30), (30, 30)]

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

    # Make callback to run 1 episode every eval_freq steps
    eval_callback = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=50000, render=True, verbose=0,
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

