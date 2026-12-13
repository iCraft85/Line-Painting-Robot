import pygame
import math
import os
import csv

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

def get_csv_autonomous(filename="waypoints.csv"):
    """Reads x, y waypoints from a CSV file located in the same directory as mission.py."""
    
    # Get the directory where this current script (mission.py) is saved
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, filename)

    if not os.path.exists(file_path):
        print(f"Error: Could not find {filename} at {file_path}!")
        return

    print(f"Loading autonomous mission from {file_path}...")

    drivetrain = Drivetrain.get_instance()
    
    with open(file_path, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            target_x = float(row['x'])
            target_y = float(row['y'])
            
            yield from drivetrain.drive_to_point(target_x, target_y)

def get_autonomous():
    """Returns a generator for autonomous behavior."""
    # yield from get_csv_autonomous("straight.csv")
    yield from get_csv_autonomous("waypoints.csv")
    
