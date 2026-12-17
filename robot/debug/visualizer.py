import math
import sys

import pygame


class RobotVisualizer:
    def __init__(self, width: int = 800, height: int = 600, scale: float = 100.0,
                 sprayer_offset=None):
        pygame.init()
        self.width = width
        self.height = height
        self.scale = scale  # Pixels per meter
        # (forward, left) in meters from the axle middle, or None to hide it
        self.sprayer_offset = sprayer_offset
        
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Robot Sim Visualizer & Paint Trail")
        
        # Store points for the paint system (x, y in meters)
        self.paint_trail = []
        self.sprayer_trail = []

    def update(self, pose: dict):
        """Draws the field, robot, heading vector, and paint trail."""
        # 1. Handle window events (prevents window freezing)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # 2. Clear screen with a clean white background
        self.screen.fill((255, 255, 255))

        # Define screen center as the world origin (0, 0)
        origin_x = self.width // 2
        origin_y = self.height // 2

        robot_x = pose['x']
        robot_y = pose['y']
        theta = pose['theta']

        # 3. Paint System: Append point if robot has moved enough
        if not self.paint_trail or math.hypot(self.paint_trail[-1][0] - robot_x, self.paint_trail[-1][1] - robot_y) > 0.05:
            self.paint_trail.append((robot_x, robot_y))

        # Draw all recorded paint trail dots
        for pt in self.paint_trail:
            px = int(origin_x + pt[0] * self.scale)
            py = int(origin_y - pt[1] * self.scale)  # Invert Y-axis for standard Cartesian coordinates
            pygame.draw.circle(self.screen, (200, 200, 200), (px, py), 3)

        # Sprayer position: the offset rotated by the heading, added to the robot position
        if self.sprayer_offset is not None:
            forward, left = self.sprayer_offset
            sprayer_x = robot_x + forward * math.cos(theta) - left * math.sin(theta)
            sprayer_y = robot_y + forward * math.sin(theta) + left * math.cos(theta)

            if not self.sprayer_trail or math.dist(self.sprayer_trail[-1], (sprayer_x, sprayer_y)) > 0.02:
                self.sprayer_trail.append((sprayer_x, sprayer_y))

            for pt in self.sprayer_trail:
                px = int(origin_x + pt[0] * self.scale)
                py = int(origin_y - pt[1] * self.scale)
                pygame.draw.circle(self.screen, (255, 150, 0), (px, py), 3)

        # 4. Draw Robot Body
        rx = int(origin_x + robot_x * self.scale)
        ry = int(origin_y - robot_y * self.scale)
        robot_radius = int(0.2 * self.scale)  # Assuming 0.4m diameter robot width
        
        # Robot outer body (Blue circle)
        pygame.draw.circle(self.screen, (50, 100, 250), (rx, ry), robot_radius)

        # 5. Draw Heading Indicator Line (Red line showing where front points)
        hx = rx + int(robot_radius * math.cos(theta))
        hy = ry - int(robot_radius * math.sin(theta))
        pygame.draw.line(self.screen, (250, 50, 50), (rx, ry), (hx, hy), 3)

        # 6. Draw Center Paint Point
        pygame.draw.circle(self.screen, (0, 0, 0), (rx, ry), 4)

        # Sprayer marker, with an arm back to the robot center
        if self.sprayer_offset is not None:
            sx = int(origin_x + sprayer_x * self.scale)
            sy = int(origin_y - sprayer_y * self.scale)
            pygame.draw.line(self.screen, (120, 120, 120), (rx, ry), (sx, sy), 2)
            pygame.draw.circle(self.screen, (255, 100, 0), (sx, sy), 6)

        # Refresh display
        pygame.display.flip()