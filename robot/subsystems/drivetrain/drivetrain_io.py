from abc import ABC, abstractmethod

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
    def __init__(self):
        self.left_velocity = 0.0
        self.right_velocity = 0.0

        self.left_position = 0.0
        self.right_position = 0.0

    def set_velocity(self, left_vel, right_vel):
        self.left_velocity = left_vel
        self.right_velocity = right_vel

    def get_encoder_positions(self):
        return (self.left_position, self.right_position)

    def update(self):
        dt = 0.02
        self.left_position += self.left_velocity * dt
        self.right_position += self.right_velocity * dt


class DrivetrainHardwareIO(DrivetrainIO):
    def __init__(self):
        pass

    def set_velocity(self, left_vel, right_vel):
        pass

    def update(self) -> None:
        pass