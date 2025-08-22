# import pygame
# import pymunk
#
# def convert_coordinates(point):
#     return int(point.x), 800 - int(point.y)
#
# class Gripper2():
#     def __init__(self, space, design_vector=(200, 120, 120, 120, 120)):
#
#         base_width = design_vector[0]
#         lf1_length = design_vector[1]
#         rf1_length = design_vector[2]
#         lf2_length = design_vector[3]
#         rf2_length = design_vector[4]
#
#         height = max(lf1_length + lf2_length, rf1_length + rf2_length) + 250
#         # Create the base of the gripper
#         self.base = Base(space, height, base_width)
#         # Create the arm
#         self.arm = Arm(space, self.base)
#         # Create the left finger part 1
#         self.left_finger1 = Finger1(space, self.base.body.local_to_world(self.base.shape.a), self.base, lf1_length, side='left')
#         # Create the left finger part 2
#         self.left_finger2 = Finger2(space, self.left_finger1.body.local_to_world(self.left_finger1.shape.b), lf2_length, self.left_finger1)
#         # Create the right finger part 1
#         self.right_finger1 = Finger1(space, self.base.body.local_to_world(self.base.shape.b), self.base, rf1_length, side='right')
#         # Create the right finger part 2
#         self.right_finger2 = Finger2(space, self.right_finger1.body.local_to_world(self.right_finger1.shape.b), rf2_length, self.right_finger1)
#
#     def draw(self):
#         # Draw
#         self.arm.draw()
#         self.base.draw()
#         self.left_finger1.draw()
#         self.left_finger2.draw()
#         self.right_finger1.draw()
#         self.right_finger2.draw()
#
#
# class Arm():
#     def __init__(self, space, base):
#         self.body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
#         self.body.position = base.body.position
#         self.shape = pymunk.Segment(self.body, (0, 0), (0, 150), 5)
#         space.add(self.body, self.shape)
#
#         self.joint = pymunk.PivotJoint(self.body, base.body, base.body.position)
#         self.joint.collide_bodies = False
#         space.add(self.joint)
#
#         # Create limit
#         self.limit = pymunk.RotaryLimitJoint(base.body, self.body, 0, 0)
#         space.add(self.limit)
#
#
#     def draw(self):
#         # Transform local endpoints into world-space
#         world_a = self.body.local_to_world(self.shape.a)
#         world_b = self.body.local_to_world(self.shape.b)
#         # Then convert to Pygame coordinates
#         x1, y1 = convert_coordinates(world_a)
#         x2, y2 = convert_coordinates(world_b)
#         # Draw the line
#         pygame.draw.line(display, (0, 255, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))
#
# class Base():
#     def __init__(self, space, height, base_width):
#         self.body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
#         self.body.position = (400, height)
#         self.shape = pymunk.Segment(self.body, (-base_width/2, 0), (base_width/2, 0), 5)
#         self.shape.density = 1
#         space.add(self.body, self.shape)
#
#     def draw(self):
#         # Transform local endpoints into world-space
#         world_a = self.body.local_to_world(self.shape.a)
#         world_b = self.body.local_to_world(self.shape.b)
#         # Then convert to Pygame coordinates
#         x1, y1 = convert_coordinates(world_a)
#         x2, y2 = convert_coordinates(world_b)
#         # Draw the line
#         pygame.draw.line(display, (255, 0, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))
#
# class Finger1():
#     def __init__(self, space, anchor, base, length=120, side='left'):
#         self.body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
#         self.body.position = anchor
#         self.shape = pymunk.Segment(self.body, (0, 0), (0, -length), 5)
#         self.shape.density = 1
#         self.shape.friction = 0.5
#         space.add(self.body, self.shape)
#
#         # Create the joint
#         if side == 'left':
#             self.joint = pymunk.PivotJoint(base.body, self.body, base.body.local_to_world(base.shape.a))
#         elif side == 'right':
#             self.joint = pymunk.PivotJoint(base.body, self.body, base.body.local_to_world(base.shape.b))
#
#         self.joint.collide_bodies = False
#         space.add(self.joint)
#
#         # Create limit
#         self.limit = pymunk.RotaryLimitJoint(base.body, self.body, -1, 1)
#         space.add(self.limit)
#
#         # Create motor
#         self.motor = pymunk.SimpleMotor(base.body, self.body, 0)
#         self.motor.max_force = 5e20
#         space.add(self.motor)
#
#     def draw(self):
#         world_a = self.body.local_to_world(self.shape.a)
#         world_b = self.body.local_to_world(self.shape.b)
#         x1, y1 = convert_coordinates(world_a)
#         x2, y2 = convert_coordinates(world_b)
#         # Draw the line
#         pygame.draw.line(display, (0, 255, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))
#
# class Finger2():
#     def __init__(self, space, anchor, length, finger_above):
#         self.body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
#         self.body.position = anchor
#         self.shape = pymunk.Segment(self.body, (0, 0), (0, -length), 5)
#         self.shape.density = 1
#         self.shape.friction = 0.5
#         space.add(self.body, self.shape)
#
#         # Create the joint
#         self.joint = pymunk.PivotJoint(finger_above.body, self.body, finger_above.body.local_to_world(finger_above.shape.b))
#         self.joint.collide_bodies = False
#         space.add(self.joint)
#
#         # Create limit
#         # self.limit = pymunk.RotaryLimitJoint(finger_above.body, self.body, -1, 1)
#         # space.add(self.limit)
#
#         # Create motor
#         self.motor = pymunk.SimpleMotor(finger_above.body, self.body, 0)
#         self.motor.max_force = 5e20
#         space.add(self.motor)
#
#     def draw(self):
#         world_a = self.body.local_to_world(self.shape.a)
#         world_b = self.body.local_to_world(self.shape.b)
#         x1, y1 = convert_coordinates(world_a)
#         x2, y2 = convert_coordinates(world_b)
#         # Draw the line
#         pygame.draw.line(display, (0, 255, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))
#
#
#

import pygame
import pymunk
import math


def convert_coordinates(point):
    return int(point.x), 800 - int(point.y)


class Gripper2():
    def __init__(self, space, design_vector):
        """
        Design vector should contain 15 values in order:
        [base_width, finger1_length, finger2_length, finger3_length, finger4_length,
         finger1_width, finger2_width, finger3_width, finger4_width,
         finger1_rotation_size, finger2_rotation_size, finger3_rotation_size, finger4_rotation_size,
         x_action, y_action]
        """

        # Extract parameters from design vector
        self.base_width = design_vector[0]
        self.finger1_length = design_vector[1]
        self.finger2_length = design_vector[2]
        self.finger3_length = design_vector[3]
        self.finger4_length = design_vector[4]
        self.finger1_width = design_vector[5]
        self.finger2_width = design_vector[6]
        self.finger3_width = design_vector[7]
        self.finger4_width = design_vector[8]

        # Rotation sizes (scaled from design vector)
        self.finger1_rotation_size = design_vector[9] / 1000
        self.finger2_rotation_size = design_vector[10] / 1000
        self.finger3_rotation_size = design_vector[11] / 1000
        self.finger4_rotation_size = design_vector[12] / 1000

        # Action point
        self.x_action = design_vector[13]
        self.y_action = design_vector[14]
        self.action_point = (self.x_action, self.y_action)

        # Store rotation sizes for easy access
        self.rotation_sizes = [
            self.finger1_rotation_size,
            self.finger2_rotation_size,
            self.finger3_rotation_size,
            self.finger4_rotation_size
        ]

        # Lengths and widths for each finger
        self.finger_lengths = [self.finger1_length, self.finger2_length,
                               self.finger3_length, self.finger4_length]
        self.finger_widths = [self.finger1_width, self.finger2_width,
                              self.finger3_width, self.finger4_width]

        # Calculate gripper height based on total finger length + 250
        total_finger_length = sum(self.finger_lengths)
        height = total_finger_length + 250

        self.base = Base(space, height, self.base_width)
        self.arm = Arm(space, self.base)

        # Store finger segments in list
        self.fingers = []

        # Create finger chain (4 fingers extending from left side of base)
        for i in range(4):
            length = self.finger_lengths[i]
            width = self.finger_widths[i]

            if i == 0:
                # First finger connects to base
                connection_point = self.base.body.local_to_world(self.base.shape.a)
                parent_body = self.base
                finger = Finger1(space, connection_point, parent_body, length, width, side='left')
            else:
                # Subsequent fingers connect to previous finger
                connection_point = self.fingers[i - 1].body.local_to_world(self.fingers[i - 1].shape.b)
                parent_body = self.fingers[i - 1]
                finger = Finger2(space, connection_point, length, width, parent_body, i)

            self.fingers.append(finger)

    def draw(self):
        self.arm.draw()
        self.base.draw()
        for finger in self.fingers:
            finger.draw()

class Arm():
    def __init__(self, space, base):
        self.body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.body.position = base.body.position
        self.shape = pymunk.Segment(self.body, (0, 0), (0, 150), 5)
        space.add(self.body, self.shape)

        self.joint = pymunk.PivotJoint(self.body, base.body, base.body.position)
        self.joint.collide_bodies = False
        space.add(self.joint)

        # Create limit
        self.limit = pymunk.RotaryLimitJoint(base.body, self.body, 0, 0)
        space.add(self.limit)


    def draw(self):
        # Transform local endpoints into world-space
        world_a = self.body.local_to_world(self.shape.a)
        world_b = self.body.local_to_world(self.shape.b)
        # Then convert to Pygame coordinates
        x1, y1 = convert_coordinates(world_a)
        x2, y2 = convert_coordinates(world_b)
        # Draw the line
        pygame.draw.line(display, (0, 255, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))

class Base():
    def __init__(self, space, height, base_width):
        self.body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
        self.body.position = (400, height)
        self.shape = pymunk.Segment(self.body, (-base_width / 2, 0), (base_width / 2, 0), 5)
        self.shape.density = 1
        space.add(self.body, self.shape)

    def draw(self):
        # Transform local endpoints into world-space
        world_a = self.body.local_to_world(self.shape.a)
        world_b = self.body.local_to_world(self.shape.b)
        # Then convert to Pygame coordinates
        x1, y1 = convert_coordinates(world_a)
        x2, y2 = convert_coordinates(world_b)
        # Draw the line
        pygame.draw.line(display, (255, 0, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))

class Finger1():
    def __init__(self, space, anchor, base, length=120, width=5, side='left'):
        self.body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
        self.body.position = anchor
        self.shape = pymunk.Segment(self.body, (0, 0), (0, -length), width)
        self.shape.density = 1
        self.shape.friction = 0.5
        space.add(self.body, self.shape)

        # Create the joint
        if side == 'left':
            self.joint = pymunk.PivotJoint(base.body, self.body, base.body.local_to_world(base.shape.a))
        elif side == 'right':
            self.joint = pymunk.PivotJoint(base.body, self.body, base.body.local_to_world(base.shape.b))

        self.joint.collide_bodies = False
        space.add(self.joint)

        # Create limit
        self.limit = pymunk.RotaryLimitJoint(base.body, self.body, -1, 1)
        space.add(self.limit)

        # Create motor
        self.motor = pymunk.SimpleMotor(base.body, self.body, 0)
        self.motor.max_force = 5e20
        space.add(self.motor)

    def draw(self):
        world_a = self.body.local_to_world(self.shape.a)
        world_b = self.body.local_to_world(self.shape.b)
        x1, y1 = convert_coordinates(world_a)
        x2, y2 = convert_coordinates(world_b)
        # Draw the line
        pygame.draw.line(display, (0, 255, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))

class Finger2():
    def __init__(self, space, anchor, length, width, finger_above, i, friction=0.5):
        self.body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
        self.body.position = anchor

        # Different orientations for each finger segment
        if i == 1:  # finger2 - vertical downward
            self.shape = pymunk.Segment(self.body, (0, 0), (0, -length), width)
        elif i == 2:  # finger3 - vertical downward
            self.shape = pymunk.Segment(self.body, (0, 0), (0, -length), width)
        elif i == 3:  # finger4 - vertical downward
            self.shape = pymunk.Segment(self.body, (0, 0), (0, -length), width)

        self.shape.density = 1
        self.shape.friction = friction
        space.add(self.body, self.shape)

        # Create the joint
        self.joint = pymunk.PivotJoint(finger_above.body, self.body,
                                       finger_above.body.local_to_world(finger_above.shape.b))
        self.joint.collide_bodies = False
        space.add(self.joint)

        # Create motor
        self.motor = pymunk.SimpleMotor(finger_above.body, self.body, 0)
        self.motor.max_force = 5e20
        space.add(self.motor)

    def draw(self):
        world_a = self.body.local_to_world(self.shape.a)
        world_b = self.body.local_to_world(self.shape.b)
        x1, y1 = convert_coordinates(world_a)
        x2, y2 = convert_coordinates(world_b)
        # Draw the line
        pygame.draw.line(display, (0, 255, 0), (x1, y1), (x2, y2), int(self.shape.radius * 2))