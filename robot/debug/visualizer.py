import math
import sys
import time

import pygame


class RobotVisualizer:
    _instance = None

    def __init__(self, width: int = 800, height: int = 600, scale: float = 100.0,
                 sprayer_offset=None):
        if RobotVisualizer._instance is not None:
            raise Exception("RobotVisualizer is a Singleton! Use RobotVisualizer.get_instance()")

        pygame.init()
        self.width = width
        self.height = height
        self.scale = scale  # Pixels per meter
        # (forward, left) in meters from the axle middle, or None to hide it
        self.sprayer_offset = sprayer_offset
        
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Robot Sim Visualizer & Paint Trail")
        
        # Positions over time, in meters
        self.center_trail = []            # robot center
        self.sprayer_position_trail = []  # sprayer, whether or not it is spraying

        self.sprayer_position = None  # current sprayer position, set by update()
        self.marked_points = []       # places where the sprayer actually marked
        self.path = []                # the shape to paint, for the browser preview
        self.paint = []               # sprayer positions while it was spraying
        self.spray_until = 0.0

        RobotVisualizer._instance = self

    @classmethod
    def initialize(cls, *args, **kwargs):
        """Call once at startup. Takes the same arguments as the constructor."""
        if cls._instance is None:
            cls(*args, **kwargs)
        return cls._instance

    @classmethod
    def get_instance(cls) -> "RobotVisualizer":
        if cls._instance is None:
            raise Exception("RobotVisualizer has not been initialized yet! Call RobotVisualizer.initialize() first.")
        return cls._instance

    def update(self, pose: dict):
        """Draws the field, robot, heading vector, and paint trail."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        self.screen.fill((255, 255, 255))

        origin_x = self.width // 2
        origin_y = self.height // 2

        robot_x = pose['x']
        robot_y = pose['y']
        theta = pose['theta']

        if not self.center_trail or math.hypot(self.center_trail[-1][0] - robot_x, self.center_trail[-1][1] - robot_y) > 0.05:
            self.center_trail.append((robot_x, robot_y))

        for pt in self.center_trail:
            px = int(origin_x + pt[0] * self.scale)
            py = int(origin_y - pt[1] * self.scale)  # Invert Y-axis for standard Cartesian coordinates
            pygame.draw.circle(self.screen, (200, 200, 200), (px, py), 3)

        # Without a sprayer offset, marks go at the robot center
        self.sprayer_position = (robot_x, robot_y)

        # Sprayer position: the offset rotated by the heading, added to the robot position
        if self.sprayer_offset is not None:
            forward, left = self.sprayer_offset
            sprayer_x = robot_x + forward * math.cos(theta) - left * math.sin(theta)
            sprayer_y = robot_y + forward * math.sin(theta) + left * math.cos(theta)

            self.sprayer_position = (sprayer_x, sprayer_y)

            if not self.sprayer_position_trail or math.dist(self.sprayer_position_trail[-1], (sprayer_x, sprayer_y)) > 0.02:
                self.sprayer_position_trail.append((sprayer_x, sprayer_y))

            for pt in self.sprayer_position_trail:
                px = int(origin_x + pt[0] * self.scale)
                py = int(origin_y - pt[1] * self.scale)
                pygame.draw.circle(self.screen, (255, 150, 0), (px, py), 3)

        if time.monotonic() < self.spray_until:
            self.paint.append(self.sprayer_position)

        # Robot body
        rx = int(origin_x + robot_x * self.scale)
        ry = int(origin_y - robot_y * self.scale)
        robot_radius = int(0.2 * self.scale)  # Assuming 0.4m diameter robot width
        
        # Robot outer body (Blue circle)
        pygame.draw.circle(self.screen, (50, 100, 250), (rx, ry), robot_radius)

        # Heading vector (Red line)
        hx = rx + int(robot_radius * math.cos(theta))
        hy = ry - int(robot_radius * math.sin(theta))
        pygame.draw.line(self.screen, (250, 50, 50), (rx, ry), (hx, hy), 3)

        pygame.draw.circle(self.screen, (0, 0, 0), (rx, ry), 4)

        if self.sprayer_offset is not None:
            sx = int(origin_x + sprayer_x * self.scale)
            sy = int(origin_y - sprayer_y * self.scale)
            pygame.draw.line(self.screen, (120, 120, 120), (rx, ry), (sx, sy), 2)
            pygame.draw.circle(self.screen, (255, 100, 0), (sx, sy), 6)

        # Marked points: larger purple dots
        for mark_x, mark_y in self.marked_points:
            px = int(origin_x + mark_x * self.scale)
            py = int(origin_y - mark_y * self.scale)
            pygame.draw.circle(self.screen, (150, 0, 200), (px, py), 5)

        # Refresh display
        pygame.display.flip()

    def mark_point(self, duration):
        """Record a mark at the current sprayer position, spraying for duration seconds. Shown from the next update()."""
        self.spray_until = time.monotonic() + duration
        if self.sprayer_position is not None:
            self.marked_points.append(self.sprayer_position)