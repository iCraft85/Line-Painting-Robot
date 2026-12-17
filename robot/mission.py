import csv
import math
import os

import pygame
from main import SPRAYER_POSITION
from subsystems.drivetrain import Drivetrain
from subsystems.sprayer.sprayer import Sprayer


def run_teleop():
    """Reads WASD keyboard inputs and commands the drivetrain."""

    keys = pygame.key.get_pressed()

    forward = 0.0
    rotation = 0.0

    # W / S for forward and reverse
    if keys[pygame.K_w]:
        forward += 1.0
    if keys[pygame.K_s]:
        forward -= 1.0

    # A / D for turning
    if keys[pygame.K_a]:
        rotation -= 1.0  # Turn left
    if keys[pygame.K_d]:
        rotation += 1.0  # Turn right

    if keys[pygame.K_m]:
        Sprayer.get_instance().mark_point()

    # Send commands to the drivetrain singleton
    drivetrain = Drivetrain.get_instance()
    drivetrain.arcade_drive(forward, -rotation)

def get_csv_autonomous(filename="waypoints.csv"):
    drivetrain = Drivetrain.get_instance()
    path = get_path_from_csv(filename)
    yield from drivetrain.follow_path(path, offset=None) # no sprayer offset

def get_path_from_csv(filename="waypoints.csv"):
    # Get the directory where this current script (mission.py) is saved
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, filename)

    if not os.path.exists(file_path):
        print(f"Error: Could not find {filename} at {file_path}!")
        return

    print(f"Loading autonomous mission from {file_path}...")
    
    with open(file_path, mode='r') as file:
        waypoints = [(float(row['x']), float(row['y'])) for row in csv.DictReader(file)]

    
    return waypoints

def get_arrow_autonomous(arrow_length=1.0):
    drivetrain = Drivetrain.get_instance()
    path = get_path_from_csv("arrow_path.csv")

    # Modify path with arrow size
    path_arrow_height = max(abs(x) for x, y in path)

    scale_factor = arrow_length / path_arrow_height if path_arrow_height != 0 else 1.0
    path = [(x * scale_factor, y * scale_factor) for x, y in path]

    # Shift the path so that it doesn't try to start on top of the robot
    path = [(x + 0.5, y) for x, y in path]

    # The CSV is relative to the robot. Place it where the robot is and faces now,
    # since the mapping spin leaves it a little off its starting pose.
    pose = drivetrain.get_pose()
    c, s = math.cos(pose["theta"]), math.sin(pose["theta"])
    path = [(pose["x"] + c * x - s * y, pose["y"] + s * x + c * y) for x, y in path]

    # Start from the right point
    path = [drivetrain.get_point_position(SPRAYER_POSITION)] + path

    yield from drivetrain.follow_path(
        path, offset=SPRAYER_POSITION,
        speed=0.20, max_wheel_speed=0.25,
        on_trigger=Sprayer.get_instance().mark_point,   # or your sprayer's method
        trigger_spacing=0.10,
        lead_in=True,
    )

def get_autonomous(navigator):
    """Returns a yield loop with auto actions"""
    yield from navigator.map_surroundings()
    # yield from get_csv_autonomous("straight.csv")
    yield from get_arrow_autonomous()