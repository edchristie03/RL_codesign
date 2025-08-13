import pygame
import pymunk
import numpy as np


from Other_tasks.pymunk_experiments_peg.grippers import Gripper2
from Other_tasks.pymunk_experiments_peg.objects import Ball, Floor, Poly, Walls
from Other_tasks.pymunk_experiments_peg import objects, grippers

def game(space):

    floor = Floor(space, 20)
    gripper = Gripper2(space, (300, 3))  # finger_length, number_of_fingers
    walls = Walls(space)
    object = Ball(space, 25.1)  # radius

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return

        # Function to get action from observation

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    gripper.left_fingers[-1].body.angle += 0.1
                if event.key == pygame.K_RIGHT:
                    gripper.left_fingers[-1].body.angle -= 0.1
                if event.key == pygame.K_UP:
                    gripper.left_fingers[-2].body.angle += 0.1
                if event.key == pygame.K_DOWN:
                    gripper.left_fingers[-2].body.angle -= 0.1
                # Left finger 10
                if event.key == pygame.K_q:  # open
                    gripper.left_finger1.body.angle -= 0.1 if gripper.left_finger1.body.angle > -1 else 0.0
                if event.key == pygame.K_a:  # close
                    gripper.left_finger1.body.angle += 0.1 if gripper.left_finger1.body.angle < 0.7 else 0.0
                # Right finger 10
                if event.key == pygame.K_w:  # open
                    gripper.right_finger1.body.angle += 0.1 if gripper.right_finger1.body.angle < 1 else 0.0
                if event.key == pygame.K_s:  # close
                    gripper.right_finger1.body.angle -= 0.1 if gripper.right_finger1.body.angle > -0.7 else 0.0
                # Left finger 2
                if event.key == pygame.K_e:  # open
                    gripper.left_finger2.body.angle -= 0.1 if gripper.left_finger2.body.angle > -0.5 else 0.0
                if event.key == pygame.K_d:  # close
                    gripper.left_finger2.body.angle += 0.1 if gripper.left_finger2.body.angle < 1.5 else 0.0
                # Right finger 2
                if event.key == pygame.K_r:  # open
                    gripper.right_finger2.body.angle += 0.1 if gripper.right_finger2.body.angle < 0.5 else 0.0
                if event.key == pygame.K_f:  # close
                    gripper.right_finger2.body.angle -= 0.1 if gripper.right_finger2.body.angle > -1.5 else 0.0


        # Reward for being vertical (sin(angle) close to 0)
        angle = gripper.left_fingers[-2].body.angle - gripper.left_fingers[-3].body.angle

        # print(angle)


        # White background
        display.fill((255, 255, 255))

        # Draw the objects
        object.draw()
        floor.draw()
        gripper.draw()
        walls.draw()

        pygame.display.update()
        clock.tick(FPS)
        space.step(1/FPS)
        # gripper.arm.body.velocity = (0, 0)


if __name__ == "__main__":

    shapes = {
        "circle": [],
        "square": [(-30, -30), (30, -30), (30, 30), (-30, 30)],
        "right_triangle": [(-30, -30), (30, -30), (30, 30)],
        "equilateral_triangle": [(-30, -30), (30, -30), (0, 30)],
        "thin_rod": [(-40, -3), (40, -3), (40, 3), (-40, 3)],
        "L_shape": [(-30, -30), (10, -30), (10, -10), (30, -10), (30, 30), (-30, 30)],
        "diamond": [(0, -40), (25, 0), (0, 40), (-25, 0)],  # tall narrow diamond
        "wide_rectangle": [(-200, -10), (200, -10), (200, 10), (-200, 10)],  # very wide, short
        "pentagon": [(0, -30), (28, -9), (17, 25), (-17, 25), (-28, -9)]  # irregular pentagon
    }

    vertices = [[], [(-30, -30), (30, -30), (30, 30), (-30, 30)] ,[(-30, -30), (30, -30), (30, 30)], [(-30, -30), (30, -30), (0, 30)]]

    for name, vertex in shapes.items():

        pygame.init()
        display = pygame.display.set_mode((800, 800))
        objects.display = display
        grippers.display = display
        clock = pygame.time.Clock()
        space = pymunk.Space()
        space.gravity = (0, -1000)  # gravity
        FPS = 200

        # if vertex:
        #     object = Poly(space, vertex)
        # else:
        #     object = Ball(space, 30)

        game(space)
        pygame.quit()







