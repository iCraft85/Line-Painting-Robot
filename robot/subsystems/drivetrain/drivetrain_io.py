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

    def update(self) -> None:
        dt = 0.02
        left_angular_velocity = self.left_velocity / self.wheel_radius
        right_angular_velocity = self.right_velocity / self.wheel_radius
        self.left_position += left_angular_velocity * self.wheel_radius * dt
        self.right_position += right_angular_velocity * self.wheel_radius * dt


class DrivetrainHardwareIO(DrivetrainIO):
    def __init__(self, port, wheel_radius, ticks_per_rev=135):
        self.wheel_radius = wheel_radius
        self.meters_per_tick = 2 * math.pi * wheel_radius / ticks_per_rev

        self.left_velocity = 0.0
        self.right_velocity = 0.0

        self.left_position = 0.0
        self.right_position = 0.0

        self.buffer = b""
        self.serial = serial.Serial(port, 115200, timeout=0)
        time.sleep(2.5)  # opening the port resets the Arduino
        self.serial.write(b"R\nS 20\n")  # zero the ticks, stream telemetry at 20 Hz

    def set_velocity(self, left_vel, right_vel):
        self.left_velocity = left_vel
        self.right_velocity = right_vel

    def get_encoder_positions(self):
        return (self.left_position, self.right_position)

    def update(self) -> None:
        # Clear out stale backlog if the buffer gets backed up
        if self.serial.in_waiting > 256:
            self.serial.reset_input_buffer()
            self.buffer = b""

        # Send current velocity command to Arduino
        left = self.left_velocity / self.wheel_radius    # m/s -> wheel rad/s
        right = self.right_velocity / self.wheel_radius

        left = -left
        right = -right
        
        self.serial.write(f"V {left:.4f} {right:.4f}\n".encode())

        # Read available bytes into the buffer
        self.buffer += self.serial.read(self.serial.in_waiting)
        *lines, self.buffer = self.buffer.split(b"\n")
        
        # Keep only the latest telemetry packet to prevent lag queueing
        if len(lines) > 1:
            lines = [lines[-1]]

        for line in lines:
            fields = line.split()
            if len(fields) == 7 and fields[0] == b"E":
                self.left_position = int(fields[2]) * self.meters_per_tick
                self.right_position = int(fields[3]) * self.meters_per_tick