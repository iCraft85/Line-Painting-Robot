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

def drive_to_point(x: float, y: float):
    drivetrain = Drivetrain.get_instance()

    while True:
        current_pose = drivetrain.get_pose()
        dx = x - current_pose['x']
        dy = y - current_pose['y']
        
        distance = math.hypot(dx, dy)
        
        # Check if we're at the target
        if distance < 0.01:
            drivetrain.arcade_drive(0.0, 0.0)
            break

        target_angle = math.atan2(dy, dx)
        current_angle = current_pose['theta']
        
        # Normalize angle error [-pi, pi]
        angle_error = math.atan2(math.sin(target_angle - current_angle), math.cos(target_angle - current_angle))

        if abs(angle_error) > 0.01:
            forward = 0.0
        else:
            forward = min(0.6, distance * 1.0) # Forward speed scales with distance

        rotation = 2.0 * angle_error

        drivetrain.arcade_drive(forward, rotation)

        yield

def get_csv_autonomous(filename="waypoints.csv"):
    """Reads x, y waypoints from a CSV file located in the same directory as mission.py."""
    
    # Get the directory where this current script (mission.py) is saved
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, filename)

    if not os.path.exists(file_path):
        print(f"Error: Could not find {filename} at {file_path}!")
        return

    print(f"Loading autonomous mission from {file_path}...")
    
    with open(file_path, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            target_x = float(row['x'])
            target_y = float(row['y'])
            print(f"Driving to waypoint: ({target_x}, {target_y})")
            
            yield from drive_to_point(target_x, target_y)

def get_autonomous():
    """Returns a generator for autonomous behavior."""
    yield from get_csv_autonomous("waypoints.csv")
    
