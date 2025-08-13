import numpy as np
import pygame
import pymunk
import time
import cProfile
import pstats
from collections import defaultdict
from contextlib import contextmanager

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv, SubprocVecEnv, VecEnv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from gymnasium.vector import AsyncVectorEnv

from pymunk_experiments.grippers import Gripper2
from pymunk_experiments.objects import Ball, Floor, Poly, Walls
from pymunk_experiments import objects, grippers

# Global profiling variables
timing_stats = defaultdict(list)
profile_enabled = True


@contextmanager
def timer(name):
    """Context manager for timing code blocks"""
    if not profile_enabled:
        yield
        return

    start = time.perf_counter()
    yield
    end = time.perf_counter()
    timing_stats[name].append(end - start)


def print_timing_stats():
    """Print comprehensive timing statistics"""
    print("\n" + "=" * 80)
    print("PERFORMANCE PROFILING RESULTS")
    print("=" * 80)

    if not timing_stats:
        print("No timing data collected")
        return

    total_time = sum(sum(times) for times in timing_stats.values())

    # Sort by total time spent
    sorted_stats = sorted(timing_stats.items(), key=lambda x: sum(x[1]), reverse=True)

    print(f"{'Operation':<25} {'Calls':<8} {'Total(s)':<10} {'Avg(ms)':<10} {'%Total':<8}")
    print("-" * 80)

    for name, times in sorted_stats:
        total = sum(times)
        avg_ms = (total / len(times)) * 1000
        percent = (total / total_time) * 100
        print(f"{name:<25} {len(times):<8} {total:<10.3f} {avg_ms:<10.3f} {percent:<8.1f}")

    print("-" * 80)
    print(f"{'TOTAL':<25} {'':<8} {total_time:<10.3f} {'':<10} {'100.0':<8}")


class Environment(gym.Env):

    def __init__(self, vertex, training=True, render_mode=None):

        self.render_mode = render_mode

        with timer("env_init"):
            pygame.init()
            self.surface = pygame.Surface((800, 800))
            self.clock = pygame.time.Clock()
            self.space = pymunk.Space()
            self.space.gravity = (0, -1000)  # gravity
            self.FPS = 60

            # Quick HACK for display. Should refactor main
            objects.display = self.surface
            grippers.display = self.surface

            # Define objects in the environment
            self.gripper = Gripper2(self.space)
            self.floor = Floor(self.space, 20)
            self.walls = Walls(self.space)
            self.vertex = vertex

            if self.vertex:
                self.object = Poly(self.space, self.vertex)
            else:
                self.object = Ball(self.space, 30)

            # Define action space
            self.action_space = spaces.Discrete(13)

            # Define 8D (continuous) observation space
            high = np.array([np.inf] * 45, dtype=np.float32)
            self.observation_space = spaces.Box(-high, high, dtype=np.float32)

            # Other simulation parameters
            self.pickup_height = 400
            self.max_steps = 2500
            self.current_step = 0
            self.training = training

            self.action_history = [0] * 5  # Track last 5 actions
            self.contact_duration = {'left': 0, 'right': 0}  # Track contact duration
            self.prev_contacts = {'left': False, 'right': False}

    def reset(self, seed=None, options=None):

        with timer("reset"):
            # comply with Gym API: accept seed and options
            super().reset(seed=seed)

            with timer("reset_cleanup"):
                # Remove objects from the space
                for obj in self.space.bodies + self.space.shapes + self.space.constraints:
                    self.space.remove(obj)

            with timer("reset_recreation"):
                # Recreate the objects
                self.gripper = Gripper2(self.space)
                self.floor = Floor(self.space, radius=20)
                self.walls = Walls(self.space)

                if self.vertex:
                    self.object = Poly(self.space, self.vertex)
                else:
                    self.object = Ball(self.space, 30)

            self.current_step = 0

            # initial observation and info
            with timer("reset_observation"):
                obs = self.get_observation()
            info = {}
            return obs, info

    def step(self, action):

        with timer("step_total"):
            with timer("step_pygame_pump"):
                pygame.event.pump()

            with timer("step_action_processing"):
                dx = dy = 0
                move = 200
                rotation1 = 0.01
                rotation2 = 0.01

                if action == 0:  # Move left
                    dx = -move
                elif action == 1:  # Move right
                    dx = move
                elif action == 2:  # Move up
                    dy = move
                elif action == 3:  # Move down
                    dy = -move
                elif action == 4:  # Open gripper left finger 10
                    self.gripper.left_finger1.body.angle -= rotation1 if self.gripper.left_finger1.body.angle > -0.5 else 0.0
                elif action == 5:  # Open gripper right finger 10
                    self.gripper.right_finger1.body.angle += rotation1 if self.gripper.right_finger1.body.angle < 0.5 else 0.0
                elif action == 6:  # Close gripper left finger 10
                    self.gripper.left_finger1.body.angle += rotation1 if self.gripper.left_finger1.body.angle < 0.2 else 0.0
                elif action == 7:  # Close gripper right finger 10
                    self.gripper.right_finger1.body.angle -= rotation1 if self.gripper.right_finger1.body.angle > -0.2 else 0.0
                elif action == 8:  # Open gripper left finger 2
                    self.gripper.left_finger2.body.angle -= rotation2 if self.gripper.left_finger2.body.angle - self.gripper.left_finger1.body.angle > 0 else 0.0
                elif action == 9:  # Open gripper right finger 2
                    self.gripper.right_finger2.body.angle += rotation2 if self.gripper.right_finger2.body.angle - self.gripper.right_finger1.body.angle < 0 else 0.0
                elif action == 10:  # Close gripper left finger 2
                    self.gripper.left_finger2.body.angle += rotation2 if self.gripper.left_finger2.body.angle < 1.5 else 0.0
                elif action == 11:  # Close gripper right finger 2
                    self.gripper.right_finger2.body.angle -= rotation2 if self.gripper.right_finger2.body.angle > -1.5 else 0.0
                elif action == 12:  # Do nothing
                    None

                # Apply the action to the gripper
                self.gripper.arm.body.velocity = (dx, dy)

            with timer("physics_step"):
                # Step the simulation
                self.space.step(1 / self.FPS)
                self.current_step += 1

            with timer("get_observation"):
                # Get the observation
                observation = self.get_observation()

            with timer("get_reward"):
                # Get the reward
                reward, done, success = self.get_reward(observation)

            with timer("step_cleanup"):
                self.gripper.arm.body.velocity = (0, 0)

            truncated = False
            info = {'success': success}

            return observation, reward, done, truncated, info

    def get_observation(self):

        with timer("observation_total"):
            with timer("obs_basic_setup"):
                base = self.gripper.base.body
                obj = self.object.body

                # 10. OBJECT PROPERTIES (8 features)
                # Basic object state
                obj_pos = np.array([obj.position.x, obj.position.y])
                obj_vel = np.array([obj.velocity.x, obj.velocity.y])
                obj_orient = np.array([np.cos(obj.angle), np.sin(obj.angle)])
                obj_ang_vel = obj.angular_velocity

                # Object physical properties
                obj_mass = obj.mass
                obj_friction = self.object.shape.friction

                # Object height above floor
                floor_y = self.floor.shape.a[1] + self.floor.shape.radius
                obj_height = obj.position.y - floor_y

            with timer("obs_gripper_state"):
                # 2. GRIPPER STATE (15 features)
                base_pos = np.array([base.position.x, base.position.y])

                fingers = [self.gripper.left_finger1.body, self.gripper.left_finger2.body,
                           self.gripper.right_finger1.body, self.gripper.right_finger2.body]

                finger_angles = np.array([f.angle for f in fingers])
                finger_ang_vels = np.array([f.angular_velocity for f in fingers])

                # Gripper aperture and fingertip positions
                l_tip = self.gripper.left_finger2.body.local_to_world(self.gripper.left_finger2.shape.b)
                r_tip = self.gripper.right_finger2.body.local_to_world(self.gripper.right_finger2.shape.b)
                gap = np.linalg.norm(l_tip - r_tip)

                l_tip_rel = l_tip - obj.position
                r_tip_rel = r_tip - obj.position

            with timer("obs_collision_detection"):
                # 3. CONTACT & GRASP QUALITY METRICS (12 features)
                # Basic contact detection
                l_collision = self.gripper.left_finger2.shape.shapes_collide(self.object.shape)
                r_collision = self.gripper.right_finger2.shape.shapes_collide(self.object.shape)
                l_contact = 1.0 if l_collision.points else 0.0
                r_contact = 1.0 if r_collision.points else 0.0

                # Contact point distances from object COM
                l_contact_com_dist = 0.0
                r_contact_com_dist = 0.0
                if l_collision.points:
                    contact_point = l_collision.points[0]
                    l_contact_com_dist = np.linalg.norm(contact_point.point_a - obj.position)
                if r_collision.points:
                    contact_point = r_collision.points[0]
                    r_contact_com_dist = np.linalg.norm(contact_point.point_a - obj.position)

            with timer("obs_surface_queries"):
                # Distance to object surface for each fingertip
                l_query = self.object.shape.point_query(l_tip)
                r_query = self.object.shape.point_query(r_tip)
                l_surf_dist = max(l_query.distance, 0.0)
                r_surf_dist = max(r_query.distance, 0.0)

            with timer("obs_temporal_info"):
                # 4. TEMPORAL INFORMATION (7 features)
                # Update contact duration tracking
                self.contact_duration['left'] = self.contact_duration['left'] + 1 if l_contact else 0
                self.contact_duration['right'] = self.contact_duration['right'] + 1 if r_contact else 0

                # Contact stability (how long contacts have been maintained)
                l_contact_duration = self.contact_duration['left']
                r_contact_duration = self.contact_duration['right']

                # Recent action history (last 5 actions encoded as frequency)
                action_freq = np.bincount(self.action_history, minlength=13)[:5]  # Top 5 most common actions

            with timer("obs_geometric_calc"):
                # 5. GEOMETRIC RELATIONSHIPS (10 features)
                # More precise finger-to-object positioning
                obj_to_gripper = obj.position - base.position

                # Angles from object to each fingertip
                l_tip_angle = np.arctan2(l_tip_rel.y, l_tip_rel.x)
                r_tip_angle = np.arctan2(r_tip_rel.y, r_tip_rel.x)

                # Distance from each fingertip to object COM
                l_tip_com_dist = np.linalg.norm(l_tip_rel)
                r_tip_com_dist = np.linalg.norm(r_tip_rel)

                # Gripper orientation relative to object
                gripper_obj_angle = np.arctan2(obj_to_gripper.y, obj_to_gripper.x)

                # Gripper alignment with object (how well centered)
                horizontal_alignment = abs(base.position.x - obj.position.x)
                vertical_alignment = abs(base.position.y - obj.position.y)

            with timer("obs_task_specific"):
                # 6. TASK-SPECIFIC FEATURES (3 features)
                above_object = 1.0 if base.position.y > obj.position.y else 0.0

                # Object stability (low velocity indicates stable grasp)
                obj_stability = 1.0 / (1.0 + np.linalg.norm(obj_vel) + abs(obj_ang_vel))

            with timer("obs_concatenation"):
                # Combine all features
                obs = np.concatenate([
                    # Object properties
                    obj_pos,  # 2
                    obj_vel,  # 2
                    obj_orient,  # 2
                    [obj_ang_vel],  # 10
                    [obj_mass],  # 10
                    [obj_friction],  # 10
                    [obj_height],  # 10

                    # Gripper state
                    base_pos,  # 2
                    finger_angles,  # 4
                    finger_ang_vels,  # 4
                    [gap],  # 10

                    # Contact & grasp quality
                    [l_contact, r_contact],  # 2
                    [l_contact_com_dist, r_contact_com_dist],  # 2
                    [l_surf_dist, r_surf_dist],  # 2
                    [l_contact_duration, r_contact_duration],  # 2

                    # Temporal info
                    action_freq,  # 5

                    # Geometric relationships
                    obj_to_gripper,  # 2
                    [l_tip_angle, r_tip_angle],  # 2
                    [l_tip_com_dist, r_tip_com_dist],  # 2
                    [gripper_obj_angle],  # 10
                    [horizontal_alignment, vertical_alignment],  # 2

                    # Task-specific
                    [above_object],  # 10
                    [obj_stability],  # 10
                ], dtype=np.float32)

            return obs

    def get_reward(self, obs):

        with timer("reward_total"):
            with timer("reward_fingertip_calc"):
                # Get the fingertip world position:
                l_tip = self.gripper.left_finger2.body.local_to_world(self.gripper.left_finger2.shape.b)
                r_tip = self.gripper.right_finger2.body.local_to_world(self.gripper.right_finger2.shape.b)

                # Query distance to surface (positive outside, negative if inside)
                l_query = self.object.shape.point_query(l_tip)
                r_query = self.object.shape.point_query(r_tip)

                # Get the unsigned distance (clamp negative to zero if you only care about outside)
                l_surf_dist = max(l_query.distance, 0.0)
                r_surf_dist = max(r_query.distance, 0.0)

            with timer("reward_calculation"):
                # Reward for distance to surface
                r1 = 10 if l_surf_dist < 20 else 10 - 10 * np.tanh((l_surf_dist - 20) / 100)
                r2 = 10 if r_surf_dist < 20 else 10 - 10 * np.tanh((r_surf_dist - 20) / 100)

                # Reward is left tip is touching below COM and right tip is touching above COM (or vice versa)
                r3 = 10 if ((l_tip[1] < self.object.body.position[1] and obs[21]) and (
                            r_tip[1] > self.object.body.position[1] and obs[22])) \
                           or ((l_tip[1] > self.object.body.position[1] and obs[21]) and (
                            r_tip[1] < self.object.body.position[1] and obs[2])) else 0

                # Reward if both tips touching below COM. Either r3 or r4, can't have both
                r4 = 10 if (l_tip[1] < self.object.body.position[1] and obs[21]) and (
                            r_tip[1] < self.object.body.position[1] and obs[22]) else 0

                # Reward based on height of object if under gripper. Diminishes to a max of 100 at the target pickup height
                condition1 = self.object.body.position[1] < self.gripper.base.body.position[1]
                condition2 = self.gripper.left_finger1.body.position[0] < self.object.body.position[0] < \
                             self.gripper.right_finger1.body.position[0]

                height_off_floor = self.object.body.position[1] - 100
                norm_height = max(height_off_floor, 0) / (self.pickup_height - 100)

                r6 = 100 * np.tanh(norm_height) if (condition1 and condition2) else 0

                reward = (r1 + r2 + r3 + r4 + r6)

            with timer("reward_penalties"):
                # Touch Penalties
                b = 10 if self.gripper.left_finger2.shape.shapes_collide(
                    self.gripper.right_finger1.shape).points else 0.0
                c = 10 if self.gripper.left_finger1.shape.shapes_collide(
                    self.gripper.right_finger2.shape).points else 0.0

                # Penalty for fingers touching floor
                d = 10 if self.gripper.left_finger2.shape.shapes_collide(self.floor.shape).points else 0.0
                e = 10 if self.gripper.right_finger2.shape.shapes_collide(self.floor.shape).points else 0.0

                reward -= (b + c + d + e)

            with timer("reward_termination"):
                done = False
                success = False

                # Episode termination if max steps reached
                if self.current_step >= self.max_steps:
                    done = True
                    # Reward based on success
                    if self.object.body.position.y > self.pickup_height - 100 and (condition1 and condition2):
                        success = True
                        print("Success!")

            return reward, done, success

    def render(self, mode="human"):

        with timer("render"):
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


class ProfiledPPO(PPO):
    """PPO with profiling for key methods"""

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        with timer("ppo_collect_rollouts"):
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)

    def train(self):
        with timer("ppo_train"):
            return super().train()


if __name__ == "__main__":

    print("Starting profiled training run...")
    start_time = time.time()

    N_ENVS = 6  # Number of parallel environments

    # This determines the shape of the object to be picked up. If empty, a ball is created with radius 30
    vertex = [(-30, -30), (30, -30), (0, 30)]

    # Define the policy network architecture
    policy_kwargs = {'net_arch': [256, 256], "log_std_init": 2}





    def make_env(vertex, rank, render=False):
        """
        Factory that creates a *fresh* environment in its own process.
        `rank` is only used if you want per‑worker seeding or logging.
        """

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
            with timer("eval_callback"):
                # run the usual evaluation logic
                old_reward = self.best_mean_reward
                continue_training = super()._on_step()

                if self.best_mean_reward > old_reward:  # new best just saved
                    self.vecnormalize.save(f"normalise_stats/vecnormalize_stats_best.pkl")

                return continue_training


    with timer("env_setup"):
        # Training envs (headless, parallel)
        train_env = SubprocVecEnv([make_env(vertex, i) for i in range(N_ENVS)], start_method="spawn")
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
            eval_freq=10_000,
            deterministic=True,
            render=False,
            verbose=0,
        )

        # Evaluation env (still a single window so you can watch)
        eval_env = DummyVecEnv([make_env(vertex, 0, render=True)])
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
        eval_env.obs_rms = train_env.obs_rms  # share running stats

        # Make callback to run 10 episode every eval_freq steps
        eval_callback = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=50000, render=True, verbose=0,
                                     deterministic=True)

    with timer("model_creation"):
        # Instantiate PPO on the train_env, pass the callback to learn()
        model = ProfiledPPO(
            "MlpPolicy",
            train_env,
            n_steps=256,  # 256 × 8 = 2048 steps / update
            batch_size=512,  # must divide N_ENVS × N_STEPS
            verbose=0,
            tensorboard_log="./ppo_gripper_tensorboard/",
            policy_kwargs=policy_kwargs,
            ent_coef=0.05,
            learning_rate=1e-3,
        )

    # Run with profiling for a shorter duration to see bottlenecks
    PROFILE_TIMESTEPS = 50000  # Reduced for profiling

    print(f"Starting training for {PROFILE_TIMESTEPS} timesteps to identify bottlenecks...")

    with timer("model_learning"):
        # Enable detailed profiling
        profiler = cProfile.Profile()
        profiler.enable()

        model.learn(total_timesteps=PROFILE_TIMESTEPS, callback=[eval_callback, best_ckpt])

        profiler.disable()

    # Print our custom timing stats
    print_timing_stats()

    # Print cProfile results
    print("\n" + "=" * 80)
    print("DETAILED CPROFILE RESULTS (Top 20 Functions)")
    print("=" * 80)
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(20)

    # Save detailed profile
    stats.dump_stats('profile_results.prof')
    print(f"\nDetailed profile saved to 'profile_results.prof'")
    print("View with: python -m pstats profile_results.prof")

    total_time = time.time() - start_time
    print(f"\nTotal script runtime: {total_time:.2f} seconds")

    # Performance recommendations
    print("\n" + "=" * 80)
    print("PERFORMANCE OPTIMIZATION RECOMMENDATIONS")
    print("=" * 80)

    if timing_stats:
        sorted_stats = sorted(timing_stats.items(), key=lambda x: sum(x[1]), reverse=True)
        top_bottleneck = sorted_stats[0][0]

        recommendations = {
            "physics_step": [
                "• Reduce FPS (currently 200) - try 60-120",
                "• Use simpler collision shapes",
                "• Reduce physics iterations per step"
            ],
            "obs_collision_detection": [
                "• Cache collision results between frames",
                "• Use simpler collision detection",
                "• Reduce collision checking frequency"
            ],
            "get_observation": [
                "• Simplify observation space (remove redundant features)",
                "• Pre-compute static values",
                "• Use vectorized operations"
            ],
            "render": [
                "• Disable rendering during training",
                "• Reduce render frequency",
                "• Use headless mode"
            ]
        }

        print(f"Primary bottleneck: {top_bottleneck}")
        if top_bottleneck in recommendations:
            print("Suggestions:")
            for rec in recommendations[top_bottleneck]:
                print(rec)

        print("\nGeneral optimizations:")
        print("• Use fewer parallel environments if CPU-bound")
        print("• Reduce observation space dimensionality")
        print("• Use compiled libraries (numba/cython) for hot paths")
        print("• Profile individual object classes (Gripper2, Ball, etc.)")

    train_env.close()
    eval_env.close()

    print(f"\nProfiling complete! Check the results above to identify bottlenecks.")