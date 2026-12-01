#!/usr/bin/env python3
"""
Bench test for bld510b_serial_control.ino  (UNO R3 + two BLD-510B drivers)

    pip install pyserial
    python3 test_bld510b.py /dev/ttyACM0            # macOS: /dev/cu.usbmodem*   Windows: COM3
    python3 test_bld510b.py COM3 --speed 15 --tests protocol,spin

PUT THE WHEELS IN THE AIR FIRST and keep the 24 V supply switch within reach.
The script only commands low speeds (default 10 rad/s of a ~35 rad/s maximum), and it sends
X (stop + brake) if anything fails or you press Ctrl-C. Exit code 0 means every check passed.

Tests (--tests, comma separated; default is all of them):
  protocol  '?', 'E', 'R', 'S', and error replies. No motion.
  spin      both motors forward: speed vs command, tick rate vs speed, stream rate, timestamps.
  reverse   forward -> reverse: speed goes negative and ticks count back down.
  watchdog  stop sending V: motors must ramp to zero by themselves.
  brake     X must stop both motors quickly; the next V must be accepted (releases the brake).

Not covered: the PG signal has no direction, so the script cannot tell which way a wheel
physically turns. Check by eye that both wheels roll "forward" for positive commands (use
MOTOR B's invertDir in the sketch if one is backwards). The alarm path can't be triggered
from here either, but any alarm bit seen in the telemetry fails the run.
"""
import argparse
import math
import sys
import time
from dataclasses import dataclass

try:
    import serial
except ImportError:
    sys.exit("pyserial is required:  pip install pyserial")


@dataclass
class Sample:
    t: float      # device time, seconds (micros() wrap handled)
    ticks: tuple  # (ticks1, ticks2)
    w: tuple      # (w1, w2) rad/s
    alarm: int


class Link:
    def __init__(self, port, baud, reset_wait):
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0.05)
        self.buf = b""
        self.samples = []
        self.alarm_line = None
        self._t_prev = None
        self._t_off = 0
        self.max_w = self.tpr = self.timeout_ms = None
        time.sleep(reset_wait)               # opening the port resets an UNO R3
        self.ser.reset_input_buffer()

    def close(self):
        self.ser.close()

    # ---- line handling ----
    def _readline(self, timeout):
        end = time.monotonic() + timeout
        while True:
            i = self.buf.find(b"\n")
            if i >= 0:
                line, self.buf = self.buf[:i], self.buf[i + 1:]
                return line.decode("ascii", "replace").strip()
            if time.monotonic() >= end:
                return None
            chunk = self.ser.read(256)
            if chunk:
                self.buf += chunk

    def parse_e(self, line):
        p = line.split()
        if len(p) != 7 or p[0] != "E":
            return None
        try:
            us, t1, t2 = int(p[1]), int(p[2]), int(p[3])
            w1, w2, al = float(p[4]), float(p[5]), int(p[6])
        except ValueError:
            return None
        if self._t_prev is not None and us < self._t_prev:
            self._t_off += 2 ** 32           # micros() wrapped
        self._t_prev = us
        return Sample((us + self._t_off) * 1e-6, (t1, t2), (w1, w2), al)

    def _consume(self, line):
        """Handle lines that are never a command reply. True if consumed."""
        if not line or line.startswith("#"):
            return True
        if line.startswith("ALARM"):
            self.alarm_line = line
            return True
        return False

    def cmd(self, text, expect=("OK", "ERR"), timeout=1.0):
        self.ser.write((text + "\n").encode())
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            line = self._readline(max(0.0, end - time.monotonic()))
            if line is None:
                break
            if self._consume(line):
                continue
            if line.startswith(expect):
                return line
            s = self.parse_e(line)           # streamed telemetry arriving between reply lines
            if s:
                self.samples.append(s)
        raise TimeoutError(f"no reply to {text!r}")

    def pump(self, seconds):
        """Read and store telemetry for `seconds`."""
        end = time.monotonic() + seconds
        while True:
            rem = end - time.monotonic()
            if rem <= 0:
                break
            line = self._readline(rem)
            if line is None:
                break
            if self._consume(line):
                continue
            s = self.parse_e(line)
            if s:
                self.samples.append(s)

    def query_info(self):
        r = self.cmd("?", expect=("I ", "ERR"))
        p = r.split()
        if p[0] != "I" or len(p) != 6:
            raise RuntimeError(f"unexpected reply to '?': {r!r}")
        self.max_w, self.tpr, self.timeout_ms = float(p[3]), float(p[4]), float(p[5])
        return r

    @property
    def rad_per_tick(self):
        return 2 * math.pi / self.tpr


# ---- helpers ----
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))


def close(a, b, tol):
    return abs(a - b) <= max(tol * abs(b), 0.5)   # fractional tolerance with a 0.5 rad/s floor


def mean(xs):
    return sum(xs) / len(xs)


def tail(samples, frac):
    return samples[int(len(samples) * (1 - frac)):]


def tick_speed(samples, i, rad_per_tick):
    dt = samples[-1].t - samples[0].t
    return (samples[-1].ticks[i] - samples[0].ticks[i]) * rad_per_tick / dt


def drive(link, v1, v2, seconds, period=0.1):
    """Send V every `period` s (keeps the watchdog fed) while recording telemetry."""
    start = len(link.samples)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        r = link.cmd(f"V {v1:.3f} {v2:.3f}")
        if not r.startswith("OK"):
            raise RuntimeError(f"V rejected: {r}")
        link.pump(period)
    return link.samples[start:]


def settle(link, seconds=2.5):
    link.cmd("V 0 0")
    link.pump(seconds)


def stop_time(samples, t0, thresh=0.5):
    """Seconds after t0 until both motors are below `thresh` rad/s, or None."""
    for x in samples:
        if all(abs(w) < thresh for w in x.w):
            return x.t - t0
    return None


def alarm_free(samples):
    return all(x.alarm == 0 for x in samples)


# ---- tests ----
def test_protocol(link, args):
    print("\n== protocol ==")
    print("  " + link.query_info())
    check("'?' reports plausible limits", 5 < link.max_w < 200 and 20 < link.tpr < 5000,
          f"max {link.max_w:.2f} rad/s, {link.tpr:.0f} ticks/rev")
    r = link.cmd("E", expect=("E ", "ERR"))
    check("'E' returns a well-formed line", link.parse_e(r) is not None, r)
    for bad in ("Z", "V 1", "V a b", "V 1 2 3", "S 100"):
        r = link.cmd(bad)
        check(f"'{bad}' is rejected", r.startswith("ERR"), r)
    check("'S 0' accepted", link.cmd("S 0").startswith("OK"))
    check("'R' accepted", link.cmd("R").startswith("OK"))
    s = link.parse_e(link.cmd("E", expect=("E ", "ERR")))
    check("'R' zeroes the tick counts", s is not None and all(abs(t) <= 2 for t in s.ticks),
          f"ticks {s.ticks if s else None}")


def test_spin(link, args):
    v = args.speed
    print(f"\n== spin: both motors at +{v:g} rad/s for {args.hold:g} s ==")
    link.cmd("R")
    link.cmd("S 20")
    s = drive(link, v, v, args.hold)
    link.cmd("S 0")
    rate = len(s) / args.hold
    check("stream rate is about 20 Hz", 14 <= rate <= 26, f"{rate:.1f} Hz")
    check("timestamps strictly increase", all(b.t > a.t for a, b in zip(s, s[1:])))
    check("no alarm bits", alarm_free(s))
    t = tail(s, 0.5)
    for i, n in enumerate("AB"):
        wm = mean([x.w[i] for x in t])
        wt = tick_speed(t, i, link.rad_per_tick)
        check(f"motor {n}: measured speed matches command", close(wm, v, args.tol),
              f"{wm:.2f} vs {v:.2f} rad/s")
        check(f"motor {n}: tick rate matches reported speed", close(wt, wm, 0.05),
              f"{wt:.2f} vs {wm:.2f} rad/s")
        check(f"motor {n}: ticks counted upward", s[-1].ticks[i] > 0, f"{s[-1].ticks[i]} ticks")
        print(f"      motor {n}: {s[-1].ticks[i] / link.tpr:.2f} wheel revs since reset "
              f"(mark a wheel and count to confirm the ticks/rev)")
    print("      look: both wheels should be turning 'forward'.")
    settle(link)


def test_reverse(link, args):
    v = args.speed
    print(f"\n== reverse: +{v:g} then -{v:g} rad/s ==")
    link.cmd("R")
    link.cmd("S 20")
    drive(link, v, v, 3.0)
    peak = link.samples[-1].ticks
    t_cmd = link.samples[-1].t
    s = drive(link, -v, -v, 7.0)
    link.cmd("S 0")
    check("no alarm bits", alarm_free(s))
    t = tail(s, 0.3)
    for i, n in enumerate("AB"):
        wm = mean([x.w[i] for x in t])
        check(f"motor {n}: ends at -command", close(wm, -v, args.tol), f"{wm:.2f} vs {-v:.2f} rad/s")
        check(f"motor {n}: ticks counted back down", s[-1].ticks[i] < peak[i],
              f"{peak[i]} -> {s[-1].ticks[i]}")
        flip = next((x.t - t_cmd for x in s if x.w[i] < -0.5 * v), None)
        check(f"motor {n}: reversed within 6 s", flip is not None and flip < 6.0,
              "never" if flip is None else f"{flip:.2f} s")
    settle(link)


def test_watchdog(link, args):
    v = args.speed
    print(f"\n== watchdog: run at {v:g} rad/s, then stop sending V ==")
    if not link.timeout_ms:
        print("  watchdog disabled in firmware (CMD_TIMEOUT_MS = 0); skipped")
        return
    link.cmd("S 20")
    drive(link, v, v, 2.0)
    t0 = link.samples[-1].t
    start = len(link.samples)
    link.pump(4.0)
    link.cmd("S 0")
    s = link.samples[start:]
    st = stop_time(s, t0)
    limit = link.timeout_ms / 1000 + 2 * v / (0.5 * link.max_w) + 1.0
    check("motors stopped on their own", st is not None and st < limit,
          "never" if st is None else f"{st:.2f} s (limit {limit:.1f} s)")
    settle(link, 0.5)


def test_brake(link, args):
    v = args.speed
    print(f"\n== brake: run at {v:g} rad/s, then X ==")
    link.cmd("S 20")
    drive(link, v, v, 2.0)
    t0 = link.samples[-1].t
    start = len(link.samples)
    check("'X' accepted", link.cmd("X").startswith("OK"))
    link.pump(2.0)
    link.cmd("S 0")
    st = stop_time(link.samples[start:], t0)
    check("both motors stopped within 1.5 s", st is not None and st < 1.5,
          "never" if st is None else f"{st:.2f} s")
    check("next V is accepted (brake released)", link.cmd("V 0 0").startswith("OK"))


TESTS = {"protocol": test_protocol, "spin": test_spin, "reverse": test_reverse,
         "watchdog": test_watchdog, "brake": test_brake}
MOTION = {"spin", "reverse", "watchdog", "brake"}


def main():
    ap = argparse.ArgumentParser(description="Bench test for bld510b_serial_control.ino")
    ap.add_argument("port", help="serial port, e.g. /dev/ttyACM0 or COM3")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--speed", type=float, default=10.0, help="test speed, wheel rad/s (default 10)")
    ap.add_argument("--hold", type=float, default=4.0, help="seconds at speed in the spin test")
    ap.add_argument("--tol", type=float, default=0.10, help="speed tolerance, fraction (default 0.10)")
    ap.add_argument("--tests", default=",".join(TESTS), help="comma-separated subset")
    ap.add_argument("--reset-wait", type=float, default=2.5,
                    help="seconds to wait after opening the port (R3 auto-reset)")
    ap.add_argument("-y", "--yes", action="store_true", help="skip the safety prompt")
    args = ap.parse_args()

    names = [n.strip() for n in args.tests.split(",") if n.strip()]
    unknown = [n for n in names if n not in TESTS]
    if unknown:
        sys.exit(f"unknown test(s): {', '.join(unknown)}  (choose from {', '.join(TESTS)})")

    link = Link(args.port, args.baud, args.reset_wait)
    ok = False
    try:
        link.query_info()
        if args.speed <= 0 or args.speed > 0.8 * link.max_w:
            sys.exit(f"--speed must be between 0 and {0.8 * link.max_w:.1f} rad/s")
        if MOTION & set(names) and not args.yes:
            input("Wheels in the air and the power switch within reach? Press Enter to start... ")
        for n in names:
            TESTS[n](link, args)
        link.cmd("V 0 0")
        ok = all(results)
    except KeyboardInterrupt:
        print("\ninterrupted")
    except Exception as e:                    # noqa: BLE001 - report anything, then stop the motors
        print(f"\nERROR: {e}")
    finally:
        if not ok:
            try:
                link.cmd("X")
            except Exception:                 # noqa: BLE001
                pass
        link.close()

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if ok and results else 1)


if __name__ == "__main__":
    main()