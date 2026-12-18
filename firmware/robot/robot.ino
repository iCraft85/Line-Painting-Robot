// Robot firmware for Arduino UNO R4: two BLD-510B brushless drivers + BNO055 gyro.
// Based on Mason's bld510b_serial_control_r4 sketch, same serial protocol, with these changes:
//   - Brakes when a wheel comes to a stop (V 0 0, X, or the command watchdog), instead of letting
//     the driver coast. The brake lets go after BRAKE_HOLD_MS so the robot can be pushed by hand,
//     or at the next nonzero V.
//   - Wheel speed from the time between PG pulses, not pulses counted per 50 ms window
//     (at 0.15 m/s a window holds only ~3 pulses, so the count jumped by a third).
//   - BNO055 set up the way Mason's sketch does (which finds it), then read with single-register
//     reads at 100 kHz if that works, else 400 kHz; startup prints each step. G lines stop while
//     the IMU is silent, so the Pi sees "gyro lost" instead of a frozen yaw. If it isn't found at
//     boot, it is looked for again every 5 s while the wheels are stopped.
//   - Waits (up to 8 s, robot still) for the BNO055's gyro bias calibration at boot.
//   - Also streams A lines (linear acceleration) so the Pi can tell when the robot is still.
//
//  Host -> Arduino                      Arduino -> Host
//  --------------------------------------------------------------------------------------
//  V <w1> <w2>   velocity targets,      OK
//                wheel rad/s, signed (+ = "forward"); w1 = A = left, w2 = B = right
//  E             encoder snapshot       E <t_us> <ticks1> <ticks2> <w1> <w2> <alarm_mask>
//                                       G <t_us> <yaw_rad>            (only while the IMU answers)
//                                       A <t_us> <ax> <ay> <az>       (m/s^2, gravity removed)
//  S <hz>        stream E/G/A lines (0 = off, max 100)   OK
//  R             zero tick counts and yaw   OK
//  P <kp> <ki>   set speed-trim gains   OK
//  X             stop now and brake     OK   (no ramp; the next nonzero V releases the brake)
//                (V 0 0 also stops: it ramps down over up to 0.2 s, then brakes)
//  D <ms>        spray for ms (0 = off,   OK
//                max 1000), then off by itself
//  Z             restart the Arduino         (boot banner follows)
//  C             clear a latched alarm  OK   (releases EN, as manual 4.8 describes)
//  ?             settings               I <kp> <ki> <max_rad_s> <ticks_per_rev> <timeout_ms>
//  If it hangs for WATCHDOG_MS (e.g. the I2C bus locks up), it restarts by itself. The boot text says why it restarted.
//  errors                               ERR <reason>
//  alarm event                          ALARM A  /  ALARM B   (both motors stopped)
//  status text                          # ...   (boot banner: "# robot ready")
//
// Wiring (from Mason's sketch). A = left wheel, B = right wheel.
//            PWM->SV  F/R  EN   BK(brake)  ALM  PG(speed out)
//   motor A    D9     D7   D8   D6         A0   D2
//   motor B    D10    D4   D12  D11        A1   D3
//   BNO055: SDA A4, SCL A5.
//   Sprayer servo signal: D5. Power the servo from its own 5-6 V supply, ground shared with the R4.
//
// Libraries: Adafruit BNO055, Adafruit Unified Sensor, Servo. Flash: bash tools/flash.sh firmware/robot

#include <Arduino.h>
#include "pwm.h"   // UNO R4 PwmOut: lets us choose the PWM frequency (analogWrite is fixed at 490 Hz)
#include <Wire.h>
#include <Servo.h>
#include <WDT.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>

#define HOST_SERIAL Serial
const uint32_t HOST_BAUD = 115200;               // ignored by native USB

// ===================== drive =====================
const PinStatus EN_RUN_LEVEL  = LOW;             // V2.0 driver: runs with EN tied to GND (V2.4 is the opposite)
const float PWM_FREQ_HZ       = 1500.0f;         // manual 4.1: SV PWM must be 1-2 kHz at 5 V
const float DRIVER_MAX_RPM    = 2800.0f;         // rotor rpm at 100% duty = jumper setting. Default for 5 pole
                                                 // pairs is 2800 (manual p.11); R-SL must be fully clockwise.
const uint8_t POLE_PAIRS      = 5;               // 10-pole motor
const float GEAR_RATIO        = 15.0f;           // total reduction, motor rotor -> wheel
const float MIN_PCT           = 5.0f;            // as Mason's sketch: commands down to half of this run at 5%.
                                                 // (The manual says <6% stops the motor; 5% runs in practice.)
const bool  INVERT_DIR_A      = true;            // flip if that wheel drives backwards for positive commands
const bool  INVERT_DIR_B      = false;           // (B is mounted mirrored)

const float    ACCEL_PCT_PER_S = 500.0f;         // setpoint ramp, % of full speed per second (0 -> 100% in 0.2 s)
const uint32_t DIR_DWELL_MS    = 50;             // standstill time before F/R changes (manual 4.4: stop first)
const float    STOP_RAD_S      = 1.2f;           // "at rest" threshold for direction changes
const uint32_t WATCHDOG_MS     = 2000;           // restart if it hangs this long (the chip rounds it up to 2.8 s)
const uint32_t CMD_TIMEOUT_MS  = 500;            // 0 disables the watchdog
const uint32_t BRAKE_HOLD_MS   = 3000;           // brake this long after stopping, then let go (push by hand)
const float    VEL_ALPHA       = 0.5f;           // speed filter (1 = none)
const float    TRIM_LIMIT_PCT  = 15.0f;          // max correction the PI trim may add/subtract
const float    KP_REL          = 0.25f;          // trim gains, as a fraction of the feedforward gain
const float    KI_REL          = 0.05f;

const uint8_t CTL_MS = 5;                        // ramp / direction / alarm / output tick
const uint8_t VEL_MS = 50;                       // speed update period
const uint8_t ALM_MS = 50;                       // ALM must stay low this long to latch
const uint32_t PG_IDLE_US = 300000;              // no PG pulse for this long: wheel stopped

const uint8_t VEL_EVERY = VEL_MS / CTL_MS;
const uint8_t ALM_TICKS = ALM_MS / CTL_MS;

const float TICKS_PER_REV  = 3.0f * POLE_PAIRS * GEAR_RATIO;   // PG = 3 pulses per electrical rev (manual 4.6)
const float RAD_PER_TICK   = TWO_PI / TICKS_PER_REV;
const float MAX_RAD_S      = (DRIVER_MAX_RPM / GEAR_RATIO) * TWO_PI / 60.0f;   // wheel speed at 100% duty
const float PCT_PER_RAD_S  = 100.0f / MAX_RAD_S;
const float MIN_RAD_S      = MIN_PCT / PCT_PER_RAD_S;
const float ACCEL_RAD_S2   = ACCEL_PCT_PER_S * 0.01f * MAX_RAD_S;

float Kp = KP_REL * PCT_PER_RAD_S;               // % duty per rad/s of speed error
float Ki = KI_REL * PCT_PER_RAD_S;               // % duty per (rad/s * s)

// ===================== sprayer =====================
const uint8_t   SPRAY_PIN      = 5;
const int       SPRAY_REST_DEG  = 90;            // servo angle when not spraying (set for your linkage)
const int       SPRAY_PRESS_DEG = 120;           // servo angle that sprays
const uint32_t  SPRAY_MAX_MS   = 1000;           // longest single press
const bool      SPRAY_WIGGLE   = false;           // no spray can: swing back and forth where it would spray.
                                                 // Set to false to paint, or the line comes out dashed
const uint32_t  WIGGLE_MS      = 250;            // time for each swing

// ===================== IMU =====================
const uint8_t BNO_ADDRESS = 0x28;                // 0x29 if ADR is pulled high (tried too at boot)
const int YAW_SIGN = -1;                         // BNO055 heading increases clockwise; yaw is CCW positive
const uint8_t IMU_MS = 50;                       // read yaw at 20 Hz: fewer I2C reads, fewer lockups
const uint32_t CAL_TIMEOUT_MS = 8000;            // boot: wait at most this long for gyro calibration
const uint32_t IMU_CHECK_MS = 1000;              // chip ID check / bus recovery period

uint8_t bnoAddr = BNO_ADDRESS;
Adafruit_BNO055 *bno = nullptr;
bool  imuFound = false;       // set up at least once (at boot, or later by imuTick)
bool  imuOk = false;          // answering and set up
float yawDeg = 0.0f;          // cumulative heading since boot/R, CCW positive
float lastHeadingDeg = NAN;
float acc[3] = {0, 0, 0};
bool  accFresh = false;
uint32_t lastImuMs = 0, lastImuCheckMs = 0;
uint8_t imuFails = 0;

PwmOut pwmA(9);
PwmOut pwmB(10);

struct Motor {
  const char name;
  const uint8_t pinFR, pinEN, pinBK, pinALM;
  PwmOut *const pwm;
  const bool invertDir;
  float target, setpoint, w, integ, trim;
  int32_t lastTicks;
  uint32_t lastPulseUs;      // time of the newest PG pulse used for speed
  bool fwd;                  // current drive direction (true = positive command sign)
  bool atRest;
  uint32_t restSince;
  uint8_t almCount;
  bool braked;
  bool parked;               // stopped and already braked (and maybe released): don't brake again
  uint32_t brakedAt;
};

Motor motors[2] = {
  { 'A', 7, 8,  6,  A0, &pwmA, INVERT_DIR_A },
  { 'B', 4, 12, 11, A1, &pwmB, INVERT_DIR_B },
};

volatile int32_t  pgTicks[2] = {0, 0};
volatile int8_t   pgDir[2]   = {1, 1};
volatile uint32_t pgUs[2]    = {0, 0};

uint8_t  alarmMask   = 0;
bool     ready       = false;   // false during boot (gyro calibration): V is refused
uint32_t lastCmdMs   = 0;
uint32_t lastCtlMs   = 0;
uint8_t  velCount    = 0;
uint8_t  streamEvery = 0;       // send E/G/A every N control ticks (0 = off)
uint8_t  streamCount = 0;
Servo    sprayServo;
uint32_t sprayStartMs = 0;
uint32_t sprayMs      = 0;      // length of the pulse in progress (0 = off)

void onPG_A() { pgTicks[0] = pgTicks[0] + pgDir[0]; pgUs[0] = micros(); }
void onPG_B() { pgTicks[1] = pgTicks[1] + pgDir[1]; pgUs[1] = micros(); }

// ---------------------- IMU ----------------------
// The library's reads return made-up values when I2C fails, so registers are read one at a time.
uint32_t i2cClock = 100000;   // set by setupIMU: 100 kHz if the BNO055 works there, else 400 kHz

// Wire.begin() is called exactly once (in startWire, from setup): on the UNO R4 a second
// begin() on an open bus can leave it unusable. Speed changes and restarts go through setClock(),
// which reopens the bus at the new rate.
bool wireStarted = false;

void clearBus() {
  // A BNO055 cut off mid-transfer (by an Arduino reset, which doesn't power it down) can hold SDA
  // low forever. Clocking SCL by hand until it lets go, then a STOP, frees the bus.
  pinMode(A4, INPUT_PULLUP);   // SDA
  pinMode(A5, OUTPUT);         // SCL
  for (uint8_t k = 0; k < 16 && digitalRead(A4) == LOW; k++) {
    digitalWrite(A5, LOW);  delayMicroseconds(10);
    digitalWrite(A5, HIGH); delayMicroseconds(10);
  }
  pinMode(A4, OUTPUT);         // STOP: SDA low -> high while SCL is high
  digitalWrite(A4, LOW);  delayMicroseconds(10);
  digitalWrite(A5, HIGH); delayMicroseconds(10);
  digitalWrite(A4, HIGH); delayMicroseconds(10);
  pinMode(A4, INPUT);
  pinMode(A5, INPUT);
}

void startWire() {
  if (!wireStarted) {
    clearBus();
    Wire.begin();
    wireStarted = true;
  }
  Wire.setClock(i2cClock);
}

bool i2cAck(uint8_t a) { Wire.beginTransmission(a); return Wire.endTransmission() == 0; }

int readReg(uint8_t reg) {   // -1 if the chip doesn't answer
  Wire.beginTransmission(bnoAddr);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) return -1;
  if (Wire.requestFrom(bnoAddr, (uint8_t)1) != 1) return -1;
  return Wire.read();
}

bool imuAlive() { return readReg(0x00) == 0xA0; }   // chip ID

bool writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(bnoAddr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool reinitIMU() {
  // After a power blip the BNO055 boots into config mode. Put it back in IMU mode with a few
  // register writes: the library's begin() can wait forever for the chip, which here would
  // freeze the motor loop. About 40 ms in total.
  if (!writeReg(0x07, 0x00)) return false;   // register page 0
  if (!writeReg(0x3D, 0x00)) return false;   // config mode
  delay(20);
  if (!writeReg(0x3E, 0x00)) return false;   // normal power
  if (!writeReg(0x3F, 0x80)) return false;   // use the external crystal
  delay(10);
  if (!writeReg(0x3D, OPERATION_MODE_IMUPLUS)) return false;
  delay(10);
  return readReg(0x3D) == OPERATION_MODE_IMUPLUS;
}

bool wheelsStopped() {   // both wheels told to stop and done ramping down
  return motors[0].target == 0.0f && motors[1].target == 0.0f &&
         motors[0].setpoint == 0.0f && motors[1].setpoint == 0.0f;
}

float wrapDeg(float a) {
  while (a > 180.0f) a -= 360.0f;
  while (a <= -180.0f) a += 360.0f;
  return a;
}

float readHeading() {
  // Euler heading (deg x 16). The two bytes are separate reads, so re-read the high byte and
  // retry if the chip updated in between (the halves of two samples can be 16 deg off).
  for (uint8_t k = 0; k < 3; k++) {   // each read checked at once: a dead bus costs one timeout, not three
    int hi = readReg(0x1B);  if (hi < 0) return NAN;
    int lo = readReg(0x1A);  if (lo < 0) return NAN;
    int hi2 = readReg(0x1B); if (hi2 < 0) return NAN;
    if (hi == hi2) return (int16_t)((hi << 8) | lo) / 16.0f;
  }
  return NAN;
}

bool readLinAcc() {   // linear acceleration, 100 LSB per m/s^2
  for (uint8_t i = 0; i < 3; i++) {
    int lo = readReg(0x28 + 2 * i); if (lo < 0) return false;
    int hi = readReg(0x29 + 2 * i); if (hi < 0) return false;
    acc[i] = (int16_t)((hi << 8) | lo) / 100.0f;
  }
  return true;
}

bool setupIMU(bool hung) {   // hung: the last run hung, maybe in the library's begin(), so don't use that
  // The sequence Mason's sketch uses, which finds this BNO055: wait for an address to answer,
  // then let the library set the chip up (IMU mode: gyro + accel, no magnetometer). Then check
  // that this sketch's own register reads work. Tried at 100 kHz first (the R4's I2C can lock
  // up on the BNO055's clock stretching at 400 kHz), then at 400 kHz (Mason saw all-zero data
  // at 100 kHz). Each step is printed, so a failure shows where it stopped.
  static Adafruit_BNO055 bno28(55, 0x28, &Wire), bno29(55, 0x29, &Wire);
  const uint32_t clocks[2] = {100000, 400000};
  for (uint8_t c = 0; c < 2; c++) {
    i2cClock = clocks[c];
    startWire();
    bool a28 = false, a29 = false;
    uint32_t t0 = millis();
    while (millis() - t0 < 1200) {   // the BNO055 needs ~650 ms after power-up
      WDT.refresh();
      if ((a28 = i2cAck(0x28))) break;
      if ((a29 = i2cAck(0x29))) break;
      delay(10);
    }
    HOST_SERIAL.print(F("# I2C ")); HOST_SERIAL.print(i2cClock / 1000);
    HOST_SERIAL.print(F(" kHz: 0x28 ")); HOST_SERIAL.print(a28 ? F("answers") : F("silent"));
    HOST_SERIAL.print(F(", 0x29 ")); HOST_SERIAL.print(a29 ? F("answers\n") : F("silent\n"));
    if (!a28 && !a29) continue;
    bnoAddr = a28 ? 0x28 : 0x29;
    bno = a28 ? &bno28 : &bno29;
    WDT.refresh();
    // Still running if only the Arduino restarted: keep it, with its gyro calibration.
    bool up = imuAlive() && readReg(0x3D) == OPERATION_MODE_IMUPLUS;
    if (!up && hung) up = reinitIMU();
    else if (!up && bno->begin(OPERATION_MODE_IMUPLUS)) {
      up = true;
      Wire.setClock(i2cClock);   // the library calls Wire.begin() again; setClock reopens the bus cleanly
      bno->setExtCrystalUse(true);
      delay(50);
    }
    if (!up) { HOST_SERIAL.print(F("# BNO055 setup failed\n")); continue; }
    int id = readReg(0x00);
    HOST_SERIAL.print(F("# chip id read: ")); HOST_SERIAL.print(id, HEX); HOST_SERIAL.print(F(" (want A0)\n"));
    float h = readHeading();
    if (id != 0xA0 || isnan(h)) { HOST_SERIAL.print(F("# register reads fail at this clock\n")); continue; }
    lastHeadingDeg = h;
    imuFound = true;
    return true;
  }
  i2cClock = 100000;
  return false;
}

void waitGyroCal() {
  // The BNO055 estimates gyro bias while still. Keep answering serial (V is refused until ready).
  HOST_SERIAL.print(F("# hold still: calibrating gyro bias\n"));
  uint32_t t0 = millis();
  uint8_t gyro = 0;
  while (millis() - t0 < CAL_TIMEOUT_MS) {
    WDT.refresh();
    int cal = readReg(0x35);                     // CALIB_STAT: gyro status in bits 5-4 (0-3)
    gyro = (cal < 0) ? 0 : (cal >> 4) & 0x03;
    if (gyro >= 3) break;
    for (uint8_t k = 0; k < 10; k++) { pollSerial(); delay(5); }
  }
  HOST_SERIAL.print(gyro >= 3 ? F("# gyro calibrated\n")
                              : F("# WARNING: gyro not calibrated (was the robot moving?); yaw may drift\n"));
  lastHeadingDeg = readHeading();
  yawDeg = 0.0f;
}

void imuTick(uint32_t now) {
  if (now - lastImuCheckMs >= IMU_CHECK_MS) {      // still answering? recover the bus if not
    lastImuCheckMs = now;
    if (!imuFound) {
      // Not found at boot (unplugged, or still booting): look again every 5 s while stopped,
      // setting it up with bounded register writes, never the library's open-ended wait.
      if (++imuFails % 5 == 0 && wheelsStopped()) {
        bnoAddr = i2cAck(0x28) ? 0x28 : (i2cAck(0x29) ? 0x29 : 0);
        if (bnoAddr && imuAlive() && reinitIMU()) {
          HOST_SERIAL.print(F("# BNO055 found: yaw starts now (not calibrated: hold still a few s)\n"));
          imuFound = true; imuFails = 0; imuOk = true; lastHeadingDeg = NAN;
        }
        if (!bnoAddr) bnoAddr = BNO_ADDRESS;
      }
      return;
    }
    bool alive = imuAlive();
    if (!alive) {
      imuFails++;
      imuOk = false;
      if (imuFails % 3 == 0) startWire();   // restart the I2C peripheral (no Wire.end: it can leave the R4's bus dead)
      if (imuFails == 1 || imuFails % 10 == 0) HOST_SERIAL.print(F("# IMU not responding\n"));
    } else {
      if (readReg(0x3D) != OPERATION_MODE_IMUPLUS) {   // a power blip reboots it into config mode
        // Setting it up pauses this loop ~40 ms: only while the wheels are stopped. Until then, no yaw.
        if (!wheelsStopped()) { imuOk = false; return; }
        HOST_SERIAL.print(F("# IMU restarted: setting it up again (yaw continues from here)\n"));
        lastHeadingDeg = NAN;
        if (!reinitIMU()) { imuOk = false; return; }   // try again at the next check
      }
      if (!imuOk) {
        if (imuFails) HOST_SERIAL.print(F("# IMU responding again\n"));
        lastHeadingDeg = NAN;   // heading changes while it was silent are unknown: restart from here
      }
      imuFails = 0;
      imuOk = true;
    }
  }
  if (!imuOk || now - lastImuMs < IMU_MS) return;
  lastImuMs = now;
  float h = readHeading();
  if (isnan(h)) { imuOk = false; lastImuCheckMs = now - IMU_CHECK_MS; return; }   // check right away
  if (!isnan(lastHeadingDeg)) yawDeg += YAW_SIGN * wrapDeg(h - lastHeadingDeg);
  lastHeadingDeg = h;
  accFresh = readLinAcc();
}

// ---------------------- low level ----------------------
inline PinStatus inv(PinStatus s) { return (s == HIGH) ? LOW : HIGH; }

void setDuty(Motor &m, float pct) { m.pwm->pulse_perc(constrain(pct, 0.0f, 100.0f)); }

void setBrake(Motor &m, bool on, uint32_t now) {
  digitalWrite(m.pinBK, on ? LOW : HIGH);   // BK to GND = brake
  m.braked = on;
  if (on) m.brakedAt = now;
}

void enableAll(bool on) {
  for (uint8_t i = 0; i < 2; i++)
    digitalWrite(motors[i].pinEN, on ? EN_RUN_LEVEL : inv(EN_RUN_LEVEL));
}

void applyDirection(uint8_t i) {
  Motor &m = motors[i];
  digitalWrite(m.pinFR, (m.fwd != m.invertDir) ? HIGH : LOW);   // F/R open (HIGH) = clockwise (manual 4.4)
  pgDir[i] = m.fwd ? 1 : -1;
}

void stopAll() {
  for (uint8_t i = 0; i < 2; i++) {
    Motor &m = motors[i];
    m.target = m.setpoint = 0.0f;
    m.integ = m.trim = 0.0f;
    setDuty(m, 0.0f);
  }
}

// ---------------------- sprayer ----------------------
void moveSprayServo(uint32_t now) {
  bool press = sprayMs && (!SPRAY_WIGGLE || (now / WIGGLE_MS) % 2 == 0);
  sprayServo.write(press ? SPRAY_PRESS_DEG : SPRAY_REST_DEG);
}

void setSpray(uint32_t ms, uint32_t now) {
  sprayMs = ms;
  sprayStartMs = now;
  moveSprayServo(now);
}

// ---------------------- protocol out ----------------------
void replyOk()                              { HOST_SERIAL.print(F("OK\n")); }
void replyErr(const __FlashStringHelper *m) { HOST_SERIAL.print(F("ERR ")); HOST_SERIAL.print(m); HOST_SERIAL.print('\n'); }

void sendStream() {
  int32_t t0, t1;
  uint32_t us;
  noInterrupts();
  t0 = pgTicks[0]; t1 = pgTicks[1]; us = micros();
  interrupts();
  HOST_SERIAL.print('E');
  HOST_SERIAL.print(' '); HOST_SERIAL.print(us);
  HOST_SERIAL.print(' '); HOST_SERIAL.print(t0);
  HOST_SERIAL.print(' '); HOST_SERIAL.print(t1);
  HOST_SERIAL.print(' '); HOST_SERIAL.print(motors[0].w, 3);
  HOST_SERIAL.print(' '); HOST_SERIAL.print(motors[1].w, 3);
  HOST_SERIAL.print(' '); HOST_SERIAL.print(alarmMask);
  HOST_SERIAL.print('\n');
  if (!imuOk) return;   // silence, not a frozen value, while the IMU is down
  HOST_SERIAL.print(F("G ")); HOST_SERIAL.print(us);
  HOST_SERIAL.print(' ');     HOST_SERIAL.print(yawDeg * DEG_TO_RAD, 5);
  HOST_SERIAL.print('\n');
  if (accFresh) {
    HOST_SERIAL.print(F("A ")); HOST_SERIAL.print(us);
    for (uint8_t i = 0; i < 3; i++) { HOST_SERIAL.print(' '); HOST_SERIAL.print(acc[i], 2); }
    HOST_SERIAL.print('\n');
  }
}

// ---------------------- control ----------------------
void latchAlarm(uint8_t i) {
  alarmMask |= (1 << i);
  stopAll();
  setSpray(0, millis());
  enableAll(false);          // releasing EN is also what clears the driver's alarm (manual 4.8)
  HOST_SERIAL.print(F("ALARM ")); HOST_SERIAL.print(motors[i].name); HOST_SERIAL.print('\n');
}

void checkAlarms() {
  if (alarmMask) return;
  for (uint8_t i = 0; i < 2; i++) {
    Motor &m = motors[i];
    if (digitalRead(m.pinALM) == LOW) { if (m.almCount < 255) m.almCount++; }
    else m.almCount = 0;
    if (m.almCount >= ALM_TICKS) { latchAlarm(i); return; }
  }
}

// every VEL_MS: speed from the time between PG pulses, then PI trim
void velocityStep(uint32_t nowUs) {
  for (uint8_t i = 0; i < 2; i++) {
    Motor &m = motors[i];
    int32_t t; uint32_t tUs;
    noInterrupts(); t = pgTicks[i]; tUs = pgUs[i]; interrupts();
    int32_t n = t - m.lastTicks;
    float wRaw;
    if (n != 0) {
      uint32_t span = tUs - m.lastPulseUs;               // first to last pulse of these n
      if (span > PG_IDLE_US || span == 0) span = PG_IDLE_US;   // starting from rest: no earlier pulse
      wRaw = (float)n * RAD_PER_TICK / (span * 1e-6f);
      m.lastTicks = t;
      m.lastPulseUs = tUs;
    } else {
      uint32_t idle = nowUs - m.lastPulseUs;
      if (idle >= PG_IDLE_US) wRaw = 0.0f;
      else {   // no pulse yet: the wheel is at most one pulse per `idle` fast
        float bound = RAD_PER_TICK / (idle * 1e-6f);
        wRaw = constrain(m.w, -bound, bound);
      }
    }
    m.w += VEL_ALPHA * (wRaw - m.w);

    float mag = fabsf(m.setpoint);
    if (mag < MIN_RAD_S || alarmMask || m.braked) { m.integ = 0.0f; m.trim = 0.0f; continue; }
    float meas = m.fwd ? m.w : -m.w;      // speed along the driven direction
    float e = mag - meas;
    float dt = VEL_MS * 0.001f;
    m.integ = constrain(m.integ + Ki * e * dt, -TRIM_LIMIT_PCT, TRIM_LIMIT_PCT);
    m.trim  = constrain(Kp * e + m.integ, -TRIM_LIMIT_PCT, TRIM_LIMIT_PCT);
  }
}

// every CTL_MS: ramp, brake, direction handling, duty output
void motorStep(uint8_t i, uint32_t now) {
  Motor &m = motors[i];
  if (alarmMask) { m.setpoint = 0.0f; setDuty(m, 0.0f); return; }

  bool otherMoving = motors[1 - i].target != 0.0f;   // pivoting about this wheel: keep it braked
  if (m.braked) {
    if (m.target != 0.0f) setBrake(m, false, now);                 // new command: let go
    else {
      m.setpoint = 0.0f;
      setDuty(m, 0.0f);
      if (now - m.brakedAt >= BRAKE_HOLD_MS && !otherMoving) setBrake(m, false, now);   // parked: free to push
      return;
    }
  }
  if (m.target != 0.0f) m.parked = false;

  float tgt = m.target;
  bool flip = (tgt > 0.0f && !m.fwd) || (tgt < 0.0f && m.fwd);
  if (flip) tgt = 0.0f;                   // slow to a stop before reversing

  float step = ACCEL_RAD_S2 * CTL_MS * 0.001f;
  m.setpoint += constrain(tgt - m.setpoint, -step, step);

  // Commanded to stop and the ramp is done: brake once, instead of coasting.
  if (m.target == 0.0f && m.setpoint == 0.0f && (!m.parked || otherMoving)) {
    m.integ = m.trim = 0.0f;
    setDuty(m, 0.0f);
    setBrake(m, true, now);
    m.parked = true;
    return;
  }

  if (flip && m.setpoint == 0.0f && fabsf(m.w) < STOP_RAD_S) {
    if (!m.atRest) { m.atRest = true; m.restSince = now; }
    else if (now - m.restSince >= DIR_DWELL_MS) {
      m.fwd = !m.fwd;
      applyDirection(i);
      m.atRest = false;
    }
  } else {
    m.atRest = false;
  }

  float mag = fabsf(m.setpoint);
  float pct = 0.0f;
  if (mag > 0.0f) pct = constrain(mag * PCT_PER_RAD_S + m.trim, 0.0f, 100.0f);
  if (pct > 0.0f && pct < MIN_PCT) pct = (pct >= 0.5f * MIN_PCT) ? MIN_PCT : 0.0f;
  setDuty(m, pct);
}

void controlTick(uint32_t now) {
  if (CMD_TIMEOUT_MS && (now - lastCmdMs) > CMD_TIMEOUT_MS) {
    motors[0].target = 0.0f;   // stops and brakes through motorStep
    motors[1].target = 0.0f;
  }
  checkAlarms();
  for (uint8_t i = 0; i < 2; i++) motorStep(i, now);
  if (++velCount >= VEL_EVERY) { velCount = 0; velocityStep(micros()); }
  if (streamEvery && ++streamCount >= streamEvery) { streamCount = 0; sendStream(); }
}

// ---------------------- protocol in ----------------------
void handleLine(char *line) {
  const char *DELIM = " \t,";
  char *save = nullptr;
  char *tok = strtok_r(line, DELIM, &save);
  if (!tok) return;
  if (tok[1] != '\0') { replyErr(F("unknown command")); return; }
  char cmd = toupper(tok[0]);

  float a[2] = {0, 0};
  uint8_t n = 0;
  while ((tok = strtok_r(nullptr, DELIM, &save))) {
    if (n >= 2) { replyErr(F("too many args")); return; }
    char *end;
    float v = strtof(tok, &end);
    if (end == tok || *end != '\0' || !isfinite(v)) { replyErr(F("bad number")); return; }
    a[n++] = v;
  }

  uint32_t now = millis();
  switch (cmd) {
    case 'V':
      if (n != 2) { replyErr(F("usage V w1 w2")); return; }
      if (!ready) { replyErr(F("booting: calibrating gyro")); return; }
      if (alarmMask) { replyErr(F("alarm")); return; }
      motors[0].target = constrain(a[0], -MAX_RAD_S, MAX_RAD_S);
      motors[1].target = constrain(a[1], -MAX_RAD_S, MAX_RAD_S);
      lastCmdMs = now;
      replyOk();
      break;

    case 'E':
      if (n != 0) { replyErr(F("usage E")); return; }
      sendStream();
      break;

    case 'S':
      if (n != 1 || a[0] < 0.0f || a[0] > 100.0f) { replyErr(F("usage S hz (0-100)")); return; }
      streamEvery = (a[0] == 0.0f) ? 0
                  : (uint8_t)constrain(1000.0f / (a[0] * CTL_MS) + 0.5f, 1.0f, 255.0f);
      streamCount = 0;
      replyOk();
      break;

    case 'R':
      if (n != 0) { replyErr(F("usage R")); return; }
      noInterrupts();
      pgTicks[0] = 0; pgTicks[1] = 0;
      interrupts();
      motors[0].lastTicks = 0; motors[1].lastTicks = 0;
      yawDeg = 0.0f;
      replyOk();
      break;

    case 'P':
      if (n != 2 || a[0] < 0.0f || a[1] < 0.0f) { replyErr(F("usage P kp ki")); return; }
      Kp = a[0]; Ki = a[1];
      motors[0].integ = motors[1].integ = 0.0f;
      replyOk();
      break;

    case 'X':
      if (n != 0) { replyErr(F("usage X")); return; }
      stopAll();
      setSpray(0, now);
      for (uint8_t i = 0; i < 2; i++) { setBrake(motors[i], true, now); motors[i].parked = true; }
      replyOk();
      break;

    case 'D':
      if (n != 1 || a[0] < 0.0f || a[0] > SPRAY_MAX_MS) { replyErr(F("usage D ms (0-1000)")); return; }
      if (a[0] > 0.0f && (!ready || alarmMask)) { replyErr(F("not ready to spray")); return; }
      setSpray((uint32_t)a[0], now);
      replyOk();
      break;

    case 'Z':
      stopAll();
      setSpray(0, now);
      NVIC_SystemReset();
      break;

    case 'C':
      if (n != 0) { replyErr(F("usage C")); return; }
      if (!alarmMask) { replyOk(); return; }           // nothing to clear
      enableAll(false);                                // manual 4.8: an alarm clears when EN is released
      delay(50);
      if (digitalRead(motors[0].pinALM) == LOW || digitalRead(motors[1].pinALM) == LOW) {
        replyErr(F("alarm still active: check wiring/load, or power-cycle the driver"));
        return;
      }
      alarmMask = 0;
      motors[0].almCount = motors[1].almCount = 0;
      enableAll(true);
      replyOk();
      break;

    case '?':
      HOST_SERIAL.print(F("I "));
      HOST_SERIAL.print(Kp, 3);            HOST_SERIAL.print(' ');
      HOST_SERIAL.print(Ki, 3);            HOST_SERIAL.print(' ');
      HOST_SERIAL.print(MAX_RAD_S, 3);     HOST_SERIAL.print(' ');
      HOST_SERIAL.print(TICKS_PER_REV, 1); HOST_SERIAL.print(' ');
      HOST_SERIAL.print(CMD_TIMEOUT_MS);
      HOST_SERIAL.print('\n');
      break;

    default:
      replyErr(F("unknown command"));
  }
}

void pollSerial() {
  static char buf[48];
  static uint8_t len = 0;
  static bool overflow = false;

  while (HOST_SERIAL.available()) {
    char c = (char)HOST_SERIAL.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (overflow) replyErr(F("line too long"));
      else if (len > 0) { buf[len] = '\0'; handleLine(buf); }
      len = 0;
      overflow = false;
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = c;
    } else {
      overflow = true;
    }
  }
}

// ---------------------- Arduino ----------------------
bool reportReset() {   // print why the Arduino restarted. True if it hung
  uint16_t why = R_SYSTEM->RSTSR1;
  bool power = R_SYSTEM->RSTSR0 & (R_SYSTEM_RSTSR0_PORF_Msk | R_SYSTEM_RSTSR0_LVD0RF_Msk);
  R_BSP_RegisterProtectDisable(BSP_REG_PROTECT_OM_LPC_BATT);
  R_SYSTEM->RSTSR1 = 0;   // the flags stay set until cleared
  R_SYSTEM->RSTSR0 = 0;
  R_BSP_RegisterProtectEnable(BSP_REG_PROTECT_OM_LPC_BATT);
  bool hung = !power && (why & R_SYSTEM_RSTSR1_WDTRF_Msk);
  HOST_SERIAL.print(F("# restarted: "));
  HOST_SERIAL.print(power ? F("power was off or dipped\n") : hung ? F("the program hung (watchdog)\n")
                    : (why & R_SYSTEM_RSTSR1_SWRF_Msk) ? F("asked to\n") : F("reset pin, or unknown\n"));
  return hung;
}

void setup() {
  HOST_SERIAL.begin(HOST_BAUD);
  bool hung = reportReset();
  WDT.begin(WATCHDOG_MS);
  uint32_t now = millis();
  for (uint8_t i = 0; i < 2; i++) {
    Motor &m = motors[i];
    m.fwd = true;
    pinMode(m.pinFR, OUTPUT);
    pinMode(m.pinBK, OUTPUT);
    pinMode(m.pinEN, OUTPUT);
    pinMode(m.pinALM, INPUT);
    applyDirection(i);
    setBrake(m, false, now);
    m.parked = true;          // idle at boot: free to push until the first command
    if (!m.pwm->begin(PWM_FREQ_HZ, 0.0f)) {
      HOST_SERIAL.print(F("# ERROR: PWM init failed on motor ")); HOST_SERIAL.print(m.name); HOST_SERIAL.print('\n');
    }
  }
  enableAll(true);

  sprayServo.attach(SPRAY_PIN);   // after the motor PWM, so Servo takes a timer that is still free
  setSpray(0, millis());

  pinMode(2, INPUT); pinMode(3, INPUT);
  attachInterrupt(digitalPinToInterrupt(2), onPG_A, RISING);
  attachInterrupt(digitalPinToInterrupt(3), onPG_B, RISING);

  startWire();
  imuOk = setupIMU(hung);
  if (imuOk) {
    HOST_SERIAL.print(F("# BNO055 online at 0x")); HOST_SERIAL.print(bnoAddr, HEX); HOST_SERIAL.print('\n');
    waitGyroCal();
  } else {
    HOST_SERIAL.print(F("# ERROR: BNO055 not found (SDA A4, SCL A5, power): wheel odometry only\n"));
  }

  lastCtlMs = lastCmdMs = lastImuMs = lastImuCheckMs = millis();
  ready = true;
  HOST_SERIAL.print(F("# robot ready\n"));
}

void loop() {
  WDT.refresh();
  pollSerial();
  uint32_t now = millis();
  if (sprayMs && now - sprayStartMs >= sprayMs) setSpray(0, now);
  if (now - lastCtlMs >= CTL_MS) {
    lastCtlMs = now;
    if (SPRAY_WIGGLE && sprayMs) moveSprayServo(now);
    controlTick(now);
    imuTick(now);
  }
}