// IMU firmware for Arduino Uno R4 + Adafruit BNO055 (I2C on A4 = SDA, A5 = SCL).
// Streams yaw in the format robot/subsystems/drivetrain/drivetrain_io.py parses.
//
//   Pi -> Arduino:  "R"        zero yaw at the current heading
//                   "S <hz>"   stream rate (0 = off). Default 20 Hz.
//                   "Q"        print calibration status
//   Arduino -> Pi:  "G <t_ms> <yaw_rad>"   yaw CCW positive, wrapped to (-pi, pi]
//                   "A <t_ms> <ax> <ay> <az>"  linear acceleration, gravity removed (m/s^2, chip axes);
//                                          tells the Pi whether the robot is being moved
//                   "# ..."                status text (ignored by the Pi)
//
// Wiring: BNO055 SDA -> A4, SCL -> A5, VIN -> 5V, GND -> GND. RST optional (see RESET_PIN).
//
// Gyro bias: the BNO055 runs in IMU mode (gyro + accelerometer, no magnetometer,
// which motors and steel would distort). The chip estimates gyro bias on its own
// whenever it is still. At boot this sketch waits, with the robot still, until the
// chip reports the gyro fully calibrated, so yaw starts without drift.
//
// Libraries: Adafruit BNO055 and Adafruit Unified Sensor (Library Manager).

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>

// ===================== CONFIG =====================

// +1 if yaw increases when the robot turns left (CCW seen from above), else -1.
// With the board flat and its components facing up, the BNO055 heading increases
// clockwise, so -1 is right. Check with tools/imu_check.py.
const int YAW_SIGN = -1;

const uint8_t BNO_ADDRESS = 0x28;            // 0x29 if the ADR pin is pulled high
const unsigned long READ_PERIOD_MS = 50;     // 20 Hz. The chip fuses at 100 Hz on its own; fewer
                                             // I2C reads means fewer chances to hit the R4 I2C bug
// The BNO055 holds the I2C clock (clock stretching) and the R4's I2C can lock up on it. Recovery:
// reset the I2C bus, then the IMU through its RST pin if wired, then restart this Arduino
// (same as pressing its reset button, which clears it). The USB link to the Pi stays up.
const int RESET_PIN = -1;   // Arduino pin wired to the BNO055 RST pin, or -1 if not wired
const unsigned long CAL_TIMEOUT_MS = 15000;  // give up waiting for gyro calibration after this

// ==================================================

Adafruit_BNO055 bno(55, BNO_ADDRESS, &Wire);

float yawDeg = 0;          // unwrapped heading since boot, CCW positive (deg)
float zeroDeg = 0;         // yaw that "R" defines as zero
float lastHeadingDeg = 0;  // raw BNO055 heading from the previous read
unsigned long lastReadMs = 0, lastStreamMs = 0, streamPeriodMs = 50;

char lineBuf[32];
uint8_t lineLen = 0;

void startWire() {
  Wire.begin();
  Wire.setClock(100000);   // 100 kHz standard mode: the BNO055 stretches the clock, and faster rates fail on the R4
}

int readReg(uint8_t reg) {
  // One register read without the library, which returns made-up values when I2C
  // reads fail (the register's own address). -1 if the chip doesn't answer.
  Wire.beginTransmission(BNO_ADDRESS);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) return -1;
  if (Wire.requestFrom(BNO_ADDRESS, (uint8_t)1) != 1) return -1;
  return Wire.read();
}

bool imuAlive() {
  return readReg(0x00) == 0xA0;   // chip ID register
}

uint8_t gyroCal() {
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);
  return gyro;
}

void printCal() {
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);
  Serial.print("# calibration (0-3): gyro ");
  Serial.print(gyro);
  Serial.print(" accel ");
  Serial.println(accel);
}

float wrapDeg(float a) {  // to (-180, 180]
  while (a > 180) a -= 360;
  while (a <= -180) a += 360;
  return a;
}

float readHeading() {
  // Euler heading register (degrees x 16, 0-360), one byte at a time. NAN if a read failed,
  // where the library would quietly return 0.
  // The two bytes come from separate reads, so the chip may update in between; re-read the
  // high byte and retry if it changed, or the halves could mix two samples (up to 16 deg off).
  for (int attempt = 0; attempt < 3; attempt++) {
    int hi = readReg(0x1B), lo = readReg(0x1A), hi2 = readReg(0x1B);
    if (hi < 0 || lo < 0 || hi2 < 0) return NAN;
    if (hi == hi2) return (int16_t)((hi << 8) | lo) / 16.0;
  }
  return NAN;
}

bool readYaw() {
  // Accumulate heading changes so yaw never jumps at 360. False if the read failed.
  float heading = readHeading();
  if (isnan(heading)) return false;
  if (isnan(lastHeadingDeg)) {    // no baseline yet (its read failed): start from here
    lastHeadingDeg = heading;
    return true;
  }
  yawDeg += YAW_SIGN * wrapDeg(heading - lastHeadingDeg);
  lastHeadingDeg = heading;
  return true;
}

bool readLinAcc(float acc[3]) {
  // Linear acceleration registers (gravity removed), 100 LSB per m/s^2. False if a read failed.
  for (int i = 0; i < 3; i++) {
    int lo = readReg(0x28 + 2 * i), hi = readReg(0x29 + 2 * i);
    if (lo < 0 || hi < 0) return false;
    acc[i] = (int16_t)((hi << 8) | lo) / 100.0;
  }
  return true;
}

bool alive = true;            // result of the last chip ID check
unsigned long lastCheckMs = 0;
int failedChecks = 0;

void hardReset() {
  if (RESET_PIN < 0) return;
  Serial.println("# resetting the IMU through its RST pin");
  digitalWrite(RESET_PIN, LOW);
  delay(10);
  digitalWrite(RESET_PIN, HIGH);
  delay(700);                 // BNO055 boot time is about 650 ms
  Wire.end();
  startWire();
}

void calibrateGyro() {
  Serial.println("# hold still: calibrating gyro bias");
  unsigned long start = millis();
  while (gyroCal() < 3 && millis() - start < CAL_TIMEOUT_MS) {
    digitalWrite(LED_BUILTIN, (millis() / 250) % 2);   // slow blink while calibrating
    delay(50);
  }
  digitalWrite(LED_BUILTIN, LOW);
  if (gyroCal() < 3) {
    Serial.println("# WARNING: gyro not calibrated; was the robot moving? Yaw may drift.");
  } else {
    Serial.print("# gyro calibrated in ");
    Serial.print(millis() - start);
    Serial.println(" ms");
  }
  // Start yaw at zero from wherever the chip settled.
  lastHeadingDeg = readHeading();
  yawDeg = zeroDeg = 0;
}

void handleLine(char *line) {
  char *cmd = strtok(line, " \t\r");
  if (!cmd) return;
  if (strcmp(cmd, "R") == 0) {
    zeroDeg = yawDeg;
  } else if (strcmp(cmd, "S") == 0) {
    char *hz = strtok(NULL, " \t\r");
    float f = hz ? atof(hz) : 0;
    streamPeriodMs = (f > 0) ? (unsigned long)(1000.0 / f) : 0;
  } else if (strcmp(cmd, "Q") == 0) {
    printCal();
  }
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      lineBuf[lineLen] = '\0';
      handleLine(lineBuf);
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  if (RESET_PIN >= 0) {
    pinMode(RESET_PIN, OUTPUT);
    digitalWrite(RESET_PIN, HIGH);   // RST is active low
  }
  startWire();
  hardReset();   // an Arduino reset doesn't reset the IMU; start it clean in case it was stuck

  if (!bno.begin(OPERATION_MODE_IMUPLUS) || !imuAlive()) {
    // Not found on I2C: check wiring (SDA A4, SCL A5, VIN 5V or 3.3V, GND) and the address.
    for (int i = 0; i < 10; i++) {
      Serial.println("# BNO055 not found: check SDA A4, SCL A5, power and GND");
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      delay(500);
    }
    Serial.flush();
    NVIC_SystemReset();   // try again from scratch, in case I2C was stuck rather than unwired
  }
  bno.setExtCrystalUse(true);   // Adafruit board has a 32 kHz crystal: better timing, less drift
  delay(100);
  calibrateGyro();
  lastReadMs = lastStreamMs = millis();
}

void loop() {
  readSerial();
  unsigned long now = millis();

  if (now - lastCheckMs >= 1000) {   // once a second: is the IMU still answering?
    lastCheckMs = now;
    bool ok = imuAlive();
    failedChecks = ok ? 0 : failedChecks + 1;
    if (!ok) {
      Serial.println("# IMU not responding: check SDA A4, SCL A5, power and GND");
      if (failedChecks >= 3 || (failedChecks == 2 && RESET_PIN < 0)) {
        Serial.println("# I2C still stuck: restarting the Arduino (hold still while the gyro recalibrates)");
        Serial.flush();
        delay(50);
        NVIC_SystemReset();       // same as pressing the reset button
      } else if (failedChecks == 2) {
        hardReset();              // still stuck after a bus reset: restart the IMU through RST
        ok = imuAlive();
      } else {
        Wire.end();               // first try: reset the bus, which a glitch can leave stuck
        startWire();
      }
    }
    if (ok && readReg(0x3D) != OPERATION_MODE_IMUPLUS) {
      // A power blip reboots the BNO055 into config mode, where the heading stops updating.
      Serial.println("# IMU restarted: setting it up again (hold still to recalibrate the gyro)");
      bno.begin(OPERATION_MODE_IMUPLUS);
      bno.setExtCrystalUse(true);
      delay(50);
      ok = imuAlive();
      if (ok) lastHeadingDeg = readHeading();   // its heading restarted at 0
    }
    if (ok && !alive) {           // came back: headings since then are unknown, start from here
      Serial.println("# IMU responding again");
      lastHeadingDeg = readHeading();
    }
    alive = ok;
  }

  if (alive && now - lastReadMs >= READ_PERIOD_MS) {
    lastReadMs = now;
    if (!readYaw()) {
      alive = false;              // stop sending yaw; the next check recovers the bus
      lastCheckMs = now - 1000;   // and do that check right away
    }
  }

  // No yaw lines while the IMU is silent, so the Pi reports "gyro NO DATA" instead of a fake 0.
  if (alive && streamPeriodMs && now - lastStreamMs >= streamPeriodMs) {
    lastStreamMs = now;
    Serial.print("G ");
    Serial.print(now);
    Serial.print(' ');
    Serial.println(wrapDeg(yawDeg - zeroDeg) * DEG_TO_RAD, 5);
    float acc[3];
    if (readLinAcc(acc)) {
      Serial.print("A ");
      Serial.print(now);
      for (int i = 0; i < 3; i++) {
        Serial.print(' ');
        Serial.print(acc[i], 2);
      }
      Serial.println();
    }
  }
}
