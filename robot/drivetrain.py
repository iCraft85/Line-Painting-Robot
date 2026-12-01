# Takes commands from main? (or mission?) and gives wheel speeds to odometry
WHEEL_DIAMTER = 4 * 0.0254 # meters
TRACK_WIDTH = 0.25 # meters

def move_with_velocity(v, omega):
    # Convert to wheel speeds
    v_left = v - omega * TRACK_WIDTH / 2
    v_right = v + omega * TRACK_WIDTH / 2

    wheel_speed_left = v_left / WHEEL_DIAMTER
    wheel_speed_right = v_right / WHEEL_DIAMTER

    print(wheel_speed_left)


def get_wheel_speeds():
    return None