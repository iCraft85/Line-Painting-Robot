"""Reads the Arduino's serial stream for localization: gyro yaw and encoder ticks.

Separate from the drivetrain code. It sends "S <hz>" to start streaming, and motor commands
only when set_wheel_speeds() is used (the bench tool's --drive): "V <left> <right>" in rad/s,
the same command the drivetrain code sends, and "X" (stop and brake) when both wheels are commanded
to zero. Lines it understands (Mason's bld510b_serial_control_r4 sketch, firmware/imu/imu.ino):
    G <t_ms> <yaw_rad>                                  gyro yaw, CCW positive
    A <t_ms> <ax> <ay> <az>                             linear acceleration (m/s^2), gravity removed
    E <t> <left_ticks> <right_ticks> <lvel> <rvel> <status>   encoder ticks (t in us or ms)
    # ... ready                                         boot banner (tick counts restarted)

If the cable is unplugged it keeps the program running, retries the port every 2 s, and
asks the Arduino to stream again once it has rebooted. Encoder positions stay continuous
across Arduino reboots (its tick counters restart at 0).
"""

import math
import threading
import time
from collections import deque

import serial

RETRY_S = 2.0   # time between reopen attempts while unplugged
STUCK_S = 2.0   # a wheel that is driven but doesn't count for this long has a broken encoder, or is blocked
BOOT_S = 2.5    # opening the port resets the Arduino; it takes about this long to boot


class ArduinoIO:
    @classmethod
    def from_config(cls, port, robot_yaml):
        """Wheel radius and encoder counts from config/robot.yaml."""
        import yaml
        from pathlib import Path
        cfg = yaml.safe_load(Path(robot_yaml).read_text())
        return cls(port, float(cfg["wheel_radius"]), float(cfg["encoder_counts_per_rev"]))

    def __init__(self, port, wheel_radius, ticks_per_rev, stream_hz=20):
        self.port = port
        self.meters_per_tick = 2 * math.pi * wheel_radius / ticks_per_rev
        self.wheel_radius = wheel_radius
        self._wheel_cmd = None     # (left, right) rad/s to send, or None to send nothing
        self._sent_cmd, self._sent_t = None, 0.0
        self._write_lock = threading.Lock()   # set_wheel_speeds may be called from another thread
        self.stream_hz = stream_hz
        self.yaw = None            # rad, from the latest G line
        self.last_gyro_t = None    # time.monotonic() of the latest G line
        self._positions = (0.0, 0.0)   # (left, right) m since start; one tuple so readers in other
                                       # threads never see one wheel updated and not the other
        self.last_enc_t = None     # time.monotonic() of the latest E line
        self._accel = deque()     # (time.monotonic(), (ax, ay, az)) for the last few seconds
        self.down_since = None     # time.monotonic() the port was lost, while unplugged
        self.alarm = None          # motor driver that reported ALARM, until the Arduino reboots
        self.stuck = None          # "left" or "right": driven but not counting, until the Arduino restarts
        self._counts, self._counted_t = (0, 0), [0.0, 0.0]   # the last ticks, and when each wheel was last fine
        self._reset = False
        self._serial = None
        self._buffer = b""
        self._next_try = 0.0
        self._send_at, self._asked_t = None, 0.0   # when to ask for the stream, and when that was last done
        self._enc_base = (0.0, 0.0)   # positions when the Arduino last rebooted
        self._last_e_ms = None
        self._open(time.monotonic())

    @property
    def connected(self):
        return self._serial is not None

    def get_encoder_positions(self):
        return self._positions

    def set_wheel_speeds(self, left_mps, right_mps):
        """Wheel speed targets (m/s). A change is sent right away; update() repeats it every 0.1 s,
        because the firmware stops the motors if commands stop arriving. Zero on both wheels sends
        "X" once instead (stop and brake: without it the drivers coast to a stop); the next
        nonzero "V" releases the brake. Thread safe."""
        self._wheel_cmd = (left_mps / self.wheel_radius, right_mps / self.wheel_radius)
        if self._wheel_cmd != self._sent_cmd:
            try:
                self._send_wheels(time.monotonic())
            except (serial.SerialException, OSError):
                pass   # update() notices the lost port

    def reset(self):
        """Restart the Arduino and reopen the port, at the next update(). Firmware without "Z" only gets the reopening."""
        self._reset = True

    def spray(self, duration_s):
        """Spray for duration_s seconds. The Arduino times the pulse. Thread safe."""
        with self._write_lock:
            if self._serial is None or self._send_at is not None:   # unplugged, or still booting
                return
            try:
                self._serial.write(b"D %d\n" % round(duration_s * 1000))
            except (serial.SerialException, OSError):
                pass   # update() notices the lost port

    def _send_wheels(self, now):
        with self._write_lock:
            ser, cmd = self._serial, self._wheel_cmd
            if ser is None or self._send_at is not None or cmd is None:   # not open, or still booting
                return
            if cmd == (0.0, 0.0):
                if self._sent_cmd != cmd:   # brake once: on Mason's firmware any "V", even "V 0 0", releases it
                    ser.write(b"X\n")
                    self._sent_cmd, self._sent_t = cmd, now
            elif cmd != self._sent_cmd or now - self._sent_t > 0.1:
                ser.write(b"V %.4f %.4f\n" % cmd)
                self._sent_cmd, self._sent_t = cmd, now

    def accel_spread(self, window_s):
        """Largest swing of any acceleration axis over the last window_s seconds (m/s^2), or None
        if there is not enough recent data. Small means the robot is still: being pushed, bumped
        or driven shakes it. A swing, not the level, so the accelerometer's offset doesn't matter."""
        now = time.monotonic()
        samples = list(self._accel)   # a copy: another thread may be adding to it
        recent = [a for t, a in samples if now - t <= window_s]
        if len(recent) < max(3, 0.5 * window_s * 20) or now - samples[-1][0] > 0.3:
            return None
        a = list(zip(*recent))
        return max(max(axis) - min(axis) for axis in a)

    def update(self):
        """Read everything that has arrived. Call every loop."""
        now = time.monotonic()
        if self._serial is None:
            if now >= self._next_try:
                self._open(now)
            return
        if self._reset:
            self._reset = False
            try:
                self._serial.write(b"X\nZ\n")
                self._serial.flush()
            except (serial.SerialException, OSError):
                pass
            self._lost(now)
            return
        try:
            if self._send_at is None and now - max(self.last_enc_t or 0.0, self._asked_t) > 1.0:
                self._send_at = now   # the stream stopped: the request or the boot banner may have got lost
            if self._send_at is not None and now >= self._send_at:
                with self._write_lock:
                    self._serial.write(b"S %d\n" % self.stream_hz)
                    self._send_at, self._asked_t = None, now   # booted: wheel commands sent before now would be lost
            self._send_wheels(now)
            waiting = self._serial.in_waiting
            if waiting:
                self._buffer += self._serial.read(waiting)
        except (serial.SerialException, OSError):
            self._lost(now)
            return
        *lines, self._buffer = self._buffer.split(b"\n")
        if len(self._buffer) > 1000:
            self._buffer = b""   # no newline in a long time: garbage
        for line in lines:
            self._parse(line.split(), now)

    def close(self):
        with self._write_lock:
            self._close()
            self._next_try = float("inf")   # closed for good: update() must not reopen it

    def _close(self):
        if self._serial is not None:
            if self._wheel_cmd is not None:
                try:
                    self._serial.write(b"X\n")   # stop and brake now ("V 0 0" would let it coast)
                    self._serial.flush()
                except (serial.SerialException, OSError):
                    pass
            self._serial.close()
            self._serial = None

    def _open(self, now):
        try:
            ser = serial.Serial(self.port, 115200, timeout=0, write_timeout=0)
        except (serial.SerialException, OSError):
            self.down_since = self.down_since or now
            self._next_try = now + RETRY_S
            return
        with self._write_lock:
            self._send_at = now + BOOT_S   # set before the port is visible, so nothing is sent mid-boot
            self._serial = ser
            self._sent_cmd = None          # send the current command again once booted
        self._buffer = b""
        self.down_since = self.stuck = None
        self._rebase()

    def _lost(self, now):
        with self._write_lock:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
        self.down_since = now
        self._next_try = now + RETRY_S

    def _rebase(self):
        """The Arduino may have rebooted: continue from here, whatever the next reading counts from."""
        self._last_e_ms = None

    def _parse(self, f, now):
        if f[:1] == [b"#"]:
            print("Arduino:", b" ".join(f[1:]).decode(errors="replace"))
        try:   # a line garbled by a reset is skipped
            if f[:1] == [b"#"] and b"ready" in f:
                self._rebase()   # boot banner: tick counts restart at 0
                self.alarm = self.stuck = None
                self._sent_cmd = None   # resend the current command (a stop becomes a brake again)
                self._send_at = time.monotonic()   # and ask for the stream again: the port may not have closed
            elif f[:1] == [b"ALARM"]:
                self.alarm = b" ".join(f[1:]).decode(errors="replace")   # a driver faulted; motors stopped
            elif len(f) == 3 and f[0] == b"G":
                self.yaw = float(f[2])
                self.last_gyro_t = now
            elif len(f) == 5 and f[0] == b"A":
                self._accel.append((now, (float(f[2]), float(f[3]), float(f[4]))))
                while self._accel and now - self._accel[0][0] > 5.0:
                    self._accel.popleft()
            elif len(f) == 7 and f[0] == b"E":
                t, left, right = int(f[1]), int(f[2]), int(f[3])
                # Time going backwards means the Arduino rebooted (brownout), unless it is the
                # timestamp wrapping (micros() wraps every 71 minutes: a jump of almost 2^32).
                if self._last_e_ms is not None and t < self._last_e_ms and self._last_e_ms - t < 2 ** 31:
                    self._rebase()
                if self._last_e_ms is None:
                    self._enc_base = (self._positions[0] - left * self.meters_per_tick,
                                      self._positions[1] - right * self.meters_per_tick)
                self._last_e_ms = t
                driven = self._wheel_cmd or (0.0, 0.0)
                for i, (count, name) in enumerate(((left, "left"), (right, "right"))):
                    if count != self._counts[i] or abs(driven[i]) < 0.5:   # rad/s: slower gets no power
                        self._counted_t[i] = now
                    elif now - self._counted_t[i] > STUCK_S:
                        self.stuck = name
                self._counts = (left, right)
                self._positions = (self._enc_base[0] + left * self.meters_per_tick,
                                   self._enc_base[1] + right * self.meters_per_tick)
                self.last_enc_t = now
        except ValueError:
            pass
