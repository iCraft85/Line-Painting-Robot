import pygame
from subsystems.drivetrain import Drivetrain

# Track whether pygame has been initialized so we only do it once
_pygame_initialized = False

def run_teleop():
    """Reads WASD keyboard inputs and commands the drivetrain."""

    # Get continuous state of all keyboard keys
    keys = pygame.key.get_pressed()

    forward = 0.0
    rotation = 0.0

    # W / S for forward and reverse throttle
    if keys[pygame.K_w]:
        forward += 1.0
    if keys[pygame.K_s]:
        forward -= 1.0

    # A / D for turning rotation
    if keys[pygame.K_a]:
        rotation -= 1.0  # Turn left
    if keys[pygame.K_d]:
        rotation += 1.0  # Turn right

    # Send commands to the drivetrain singleton
    drivetrain = Drivetrain.get_instance()
    drivetrain.arcade_drive(forward, -rotation)

def draw_arrow():
    pass