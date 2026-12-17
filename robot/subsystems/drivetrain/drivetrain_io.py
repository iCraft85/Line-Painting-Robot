import csv
import math
import time
from abc import ABC, abstractmethod

import serial


class DrivetrainIO(ABC):
    @abstractmethod
    def set_velocity(self, left_vel: float, right_vel: float) -> None:
        """Send velocity commands to the motors."""
        pass

    @abstractmethod
    def get_encoder_positions(self) -> tuple[float, float]:
        """Return raw distances in meters traveled by left and right wheels."""
        pass

    def spray_dot(self, duration: float) -> None:
        """Spray once for duration seconds. Does not block."""
        pass

    @abstractmethod
    def update(self) -> None:
        """Called periodically to read sensors or step simulation."""
        pass

class DrivetrainSimIO(DrivetrainIO):
    def __init__(self, wheel_radius: float):
        self.wheel_radius = wheel_radius
        self.left_velocity = 0.0
        self.right_velocity = 0.0

        self.left_position = 0.0
        self.right_position = 0.0

    def set_velocity(self, left_vel: float, right_vel: float) -> None:
        self.left_velocity = left_vel
        self.right_velocity = right_vel

    def get_encoder_positions(self) -> tuple[float, float]:
        return (self.left_position, self.right_position)

    def spray_dot(self, duration: float) -> None:
        pass  # nothing to actuate in simulation

    def update(self) -> None:
        # Dummy simulation code. No inertia or sensor error
        dt = 0.02
        left_angular_velocity = self.left_velocity / self.wheel_radius
        right_angular_velocity = self.right_velocity / self.wheel_radius
        self.left_position += left_angular_velocity * self.wheel_radius * dt
        self.right_position += right_angular_velocity * self.wheel_radius * dt


class DrivetrainHardwareIO(DrivetrainIO):
    def __init__(self, port, wheel_radius, ticks_per_rev=225, log_file="velocity_log.csv"):
        self.wheel_radius = wheel_radius
        self.meters_per_tick = 2 * math.pi * wheel_radius / ticks_per_rev

        self.last_left_velocity = 0.0
        self.last_right_velocity = 0.0

        self.left_velocity = 0.0
        self.right_velocity = 0.0

        self.left_position = 0.0
        self.right_position = 0.0

        # Track latest measured velocities from telemetry (rad/s)
        self.measured_left_vel = 0.0
        self.measured_right_vel = 0.0

        # Initialize CSV logging
        self.start_time = time.time()
        self.log_fp = open(log_file, mode="w", newline="")
        self.csv_writer = csv.writer(self.log_fp)
        self.csv_writer.writerow([
            "time_s",
            "cmd_left_rad_s",
            "meas_left_rad_s",
            "cmd_right_rad_s",
            "meas_right_rad_s",
        ])

        self.buffer = b""
        self.serial = serial.Serial(port, 115200, timeout=0, write_timeout=0)
        time.sleep(2.5)  # opening the port resets the Arduino
        self.serial.write(b"R\nS 20\n")  # zero the ticks, stream telemetry at 20 Hz

    def set_velocity(self, left_vel, right_vel):
        self.last_left_velocity = self.left_velocity
        self.last_right_velocity = self.right_velocity
        self.left_velocity = left_vel
        self.right_velocity = right_vel

    def get_encoder_positions(self):
        return (self.left_position, self.right_position)

    def spray_dot(self, duration: float) -> None:
        # Sent right away. The Arduino times the pulse and turns the sprayer off itself.
        self.serial.write(f"D {round(duration * 1000)}\n".encode())

    def update(self) -> None:
        if self.serial.in_waiting > 256:
            self.serial.reset_input_buffer()
            self.buffer = b""

        # Convert m/s to rad/s
        left = self.left_velocity / self.wheel_radius
        right = self.right_velocity / self.wheel_radius

        if left != self.last_left_velocity or right != self.last_right_velocity:
            self.serial.write(f"V {left:.4f} {right:.4f}\n".encode())
            self.serial.flush()
            self.last_left_velocity = left
            self.last_right_velocity = right

        waiting = self.serial.in_waiting
        if waiting > 0:
            self.buffer += self.serial.read(waiting)

        *lines, self.buffer = self.buffer.split(b"\n")

        for line in lines:
            line = line.strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) == 3 and fields[0] == b"G":
                self.yaw = float(fields[2])
            elif len(fields) == 7 and fields[0] == b"E":
                self.left_position = int(fields[2]) * self.meters_per_tick
                self.right_position = int(fields[3]) * self.meters_per_tick
                self.measured_left_vel = float(fields[4])
                self.measured_right_vel = float(fields[5])

        # Log the commanded and measured velocities to CSV
        elapsed = time.time() - self.start_time
        self.csv_writer.writerow([
            f"{elapsed:.4f}",
            f"{left:.4f}",
            f"{self.measured_left_vel:.4f}",
            f"{right:.4f}",
            f"{self.measured_right_vel:.4f}",
        ])
        self.log_fp.flush()