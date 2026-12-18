import csv
import math
import os

import pygame
from arrow_planner import RUN_UP, Planner
from debug.visualizer import RobotVisualizer
from localization.camera import load_config
from main import SPRAYER_POSITION
from subsystems.drivetrain import Drivetrain
from subsystems.sprayer.sprayer import Sprayer

TAG_STANDOFFS = (1.0, 0.8) # meters from a tag to stop when going to localize it, for each try
TAG_CLEARANCE = 0.2 # meters between the robot's body and the middle of a tag. A tag stand is about 0.1 to each side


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

def get_missed_tags_autonomous(navigator):
    """Drives up to the tags that were seen but not localized, from one straight to the next, and adds them to the map.
    Leaves a tag out after a few tries: the arrow doesn't need all of them."""
    drivetrain = Drivetrain.get_instance()
    tries = {}
    while True:
        here = drivetrain.get_point_position()
        missed = {i: p for i, p in navigator.missed_tags().items() if tries.get(i, 0) < len(TAG_STANDOFFS)}
        if not missed:
            break
        tag_id = min(missed, key=lambda i: math.dist(here, missed[i]))
        standoff = TAG_STANDOFFS[tries.get(tag_id, 0)]
        tries[tag_id] = tries.get(tag_id, 0) + 1
        print(f"Going to localize tag {tag_id}, try {tries[tag_id]}")
        x, y = missed[tag_id]
        distance = math.dist(here, (x, y))
        travel = max(0.1, distance - standoff) # always move a little, to turn towards it
        towards = lambda d: (here[0] + d / distance * (x - here[0]), here[1] + d / distance * (y - here[1]))
        while travel > 0.1 and navigator.clearance([here, towards(travel)], drivetrain.theta)[0] < TAG_CLEARANCE:
            travel -= 0.1
        yield from drivetrain.drive_line(here, towards(travel))
        yield from navigator.hold_still()
        if not navigator.localization.in_view(tag_id): # maybe it is too dark or too bright
            yield from navigator.localization.tags.tune_exposure()
            yield from navigator.hold_still()
        yield from navigator.refine_map()
    if left_out := sorted(navigator.missed_tags()):
        print(f"Continuing without tags {left_out}")

def get_arrow_autonomous(navigator):
    """Paints the largest arrow that fits between the tags. It points the way the robot faced at startup."""
    drivetrain = Drivetrain.get_instance()
    drivetrain.io.set_velocity(0.0, 0.0)
    outline = get_path_from_csv("arrow_path.csv") # runs from x = 0 and is symmetric about y = 0
    size = max(x for x, y in outline)
    robot = load_config("robot")
    planner = Planner([(x / size - 0.5, y / size) for x, y in outline], SPRAYER_POSITION, robot["body"],
                      robot["wheel_base"], robot["caster"])
    plan = planner.plan((*drivetrain.get_point_position(), drivetrain.theta), navigator.tag_center(),
                        navigator.obstacles(), TAG_CLEARANCE)
    if plan is None:
        raise RuntimeError("no room for even the smallest arrow: move the tags further out and start again")
    print(f"Drawing a {plan.length:.2f} m arrow" + (f", passing tag {plan.tag} at {100 * plan.gap:.0f} cm" if plan.tag is not None else ""))

    RobotVisualizer.get_instance().path = plan.outline
    if navigator.localization:
        navigator.localization.restart_trail = True

    # Each spray lasts longer than the 5 cm to the next one takes, so they join into a solid line.
    # The last one starts early, to end where the side ends.
    early = Sprayer.SPRAY_TIME * drivetrain.LINE_SPEED - 0.05
    for move in plan.moves:
        if move.run_out is None:
            yield from drivetrain.drive_line(move.start, move.end, reverse=move.reverse, turn=move.turn)
        else:
            yield from drivetrain.drive_line(move.start, move.end, on_step=Sprayer.get_instance().mark_point, run_up=RUN_UP,
                                             run_out=move.run_out + early, reverse=move.reverse, turn=move.turn)

def get_autonomous(navigator):
    """Returns a yield loop with auto actions"""
    yield from navigator.map_surroundings()
    yield from navigator.refine_map()
    yield from get_missed_tags_autonomous(navigator)
    # yield from get_csv_autonomous("straight.csv")
    yield from get_arrow_autonomous(navigator)