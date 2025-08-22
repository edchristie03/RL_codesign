import pygame
import pymunk
import math


def convert_coordinates(point):
    return int(point.x), 800 - int(point.y)


class Gripper2():
    def __init__(self, space, design_vector):
        """
        Design vector should contain 10 values in order:
        [finger1_length, finger2_length, finger3_length, finger4_length,
         finger1_width, finger2_width, finger3_width, finger4_width,
         finger4_friction, action_size]
        """

        # Extract parameters from design vector
        self.finger1_length = design_vector[0]
        self.finger2_length = design_vector[1]
        self.finger3_length = design_vector[2]
        self.finger4_length = design_vector[3]
        self.finger1_width = design_vector[4]
        self.finger2_width = design_vector[5]
        self.finger3_width = design_vector[6]
        self.finger4_width = design_vector[7]

        # Friction coefficients for each finger (scaled from design vector)
        self.finger1_friction = design_vector[8] / 10
        self.finger2_friction = design_vector[9] / 10
        self.finger3_friction = design_vector[10] / 10
        self.finger4_friction = design_vector[11] / 10

        # Rotation sizes for fingers 2, 3, and 4 (scaled from design vector)
        self.finger2_rotation_size = design_vector[12] / 1000
        self.finger3_rotation_size = design_vector[13] / 1000
        self.finger4_rotation_size = design_vector[14] / 1000

        # Lengths for each finger
        self.finger_lengths = [self.finger1_length, self.finger2_length,
                               self.finger3_length, self.finger4_length]
        # Widths (radii) for each finger
        self.finger_widths = [self.finger1_width, self.finger2_width,
                              self.finger3_width, self.finger4_width]

        # Create the base of the gripper
        base_length = 200
        height = 100
        self.base = Base(space, height, base_length)

        # Store finger segments in lists
        self.left_fingers = []

        # Create left finger chain
        for i in range(4):  # 4 fingers
            length = self.finger_lengths[i]
            width = self.finger_widths[i]

            if i == 0:
                # First finger connects to base
                connection_point = self.base.body.local_to_world(self.base.shape.a)
                parent_body = self.base
                finger = Finger1(space, connection_point, parent_body, length, width, side='left')
            else:
                # Subsequent fingers connect to previous finger
                connection_point = self.left_fingers[i - 1].body.local_to_world(self.left_fingers[i - 1].shape.b)
                parent_body = self.left_fingers[i - 1]

                # Apply special friction to finger4 (index 3)
                friction = self.finger4_friction if i == 3 else 0.5
                finger = Finger2(space, connection_point, length, width, parent_body, i, friction)

            self.left_fingers.append(finger)

    def draw(self):
        self.base.draw()
        for finger in self.left_fingers:
            finger.draw()


class Base():
    def __init__(self, space, height, base_width):
        self.body = pymunk.Body(body_type=pymunk.Body.STATIC)
        self.body.position = (700, height)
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
        self.shape = pymunk.Segment(self.body, (0, 0), (0, length), width)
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

        if i == 1:
            length_adjusted = math.sqrt((length ** 2) / 2)
            self.shape = pymunk.Segment(self.body, (0, 0), (-length_adjusted, length_adjusted), width)
        elif i == 2:
            self.shape = pymunk.Segment(self.body, (0, 0), (-length, 0), width)
        elif i == 3:
            length_adjusted = math.sqrt((length ** 2) / 2)
            self.shape = pymunk.Segment(self.body, (0, 0), (-length_adjusted, -length_adjusted), width)
        elif i == 4:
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

