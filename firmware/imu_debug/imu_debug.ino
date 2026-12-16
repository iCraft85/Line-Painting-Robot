// Diagnostic for the BNO055 on the Uno R4: prints heading and gyro read two ways, 5 times a second.
//   lib: through the Adafruit library (multi-byte I2C reads)
//   raw: one register byte at a time with Wire
// plus the chip's mode, status and error registers. Turn the board while it runs.
// If raw changes but lib stays 0, multi-byte reads are failing. Reflash firmware/imu afterwards.

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BNO055.h>

const uint8_t ADDR = 0x28;   // 0x29 if ADR is pulled high
Adafruit_BNO055 bno(55, ADDR, &Wire);

int read8(uint8_t reg) {
  Wire.beginTransmission(ADDR);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) return -1;   // no ACK
  if (Wire.requestFrom(ADDR, (uint8_t)1) != 1) return -2;
  return Wire.read();
}

int16_t read16(uint8_t lsbReg) {   // two single-byte reads, little endian
  int lo = read8(lsbReg), hi = read8(lsbReg + 1);
  if (lo < 0 || hi < 0) return INT16_MIN;
  return (int16_t)((hi << 8) | lo);
}

void scan(TwoWire &bus, const char *name) {
  bus.begin();
  Serial.print("# I2C scan on "); Serial.print(name); Serial.print(":");
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    bus.beginTransmission(a);
    if (bus.endTransmission() == 0) {
      Serial.print(" 0x"); Serial.print(a, HEX);
      found++;
    }
  }
  Serial.println(found ? "" : " nothing");
}

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}
  // BNO055 answers at 0x28 (or 0x29 with ADR high). Wire = A4/A5 and SDA/SCL header; Wire1 = Qwiic connector.
  scan(Wire, "Wire (A4/A5 pins)");
  scan(Wire1, "Wire1 (Qwiic connector)");
  Wire.begin();
  Serial.print("# chip id (expect 0xA0): 0x");
  Serial.println(read8(0x00), HEX);
  bool ok = bno.begin(OPERATION_MODE_IMUPLUS);
  Serial.print("# bno.begin: ");
  Serial.println(ok ? "ok" : "FAILED");
  bno.setExtCrystalUse(true);
  delay(100);
}

void loop() {
  imu::Vector<3> e = bno.getVector(Adafruit_BNO055::VECTOR_EULER);
  imu::Vector<3> g = bno.getVector(Adafruit_BNO055::VECTOR_GYROSCOPE);
  int16_t rawH = read16(0x1A), rawGz = read16(0x18);
  uint8_t sys, gyro, accel, mag;
  bno.getCalibration(&sys, &gyro, &accel, &mag);

  Serial.print("lib: heading "); Serial.print(e.x(), 2);
  Serial.print(" roll "); Serial.print(e.y(), 2);
  Serial.print(" pitch "); Serial.print(e.z(), 2);
  Serial.print(" gyro_z "); Serial.print(g.z(), 2);
  Serial.print(" | raw: heading ");
  if (rawH == INT16_MIN) Serial.print("READ FAIL"); else Serial.print(rawH / 16.0, 2);
  Serial.print(" gyro_z ");
  if (rawGz == INT16_MIN) Serial.print("READ FAIL"); else Serial.print(rawGz / 16.0, 2);
  Serial.print(" | mode 0x"); Serial.print(read8(0x3D), HEX);   // 0x8 = IMU
  Serial.print(" status "); Serial.print(read8(0x39));          // 5 = fusion running
  Serial.print(" error "); Serial.print(read8(0x3A));           // 0 = none
  Serial.print(" | cal gyro "); Serial.print(gyro);
  Serial.print(" accel "); Serial.println(accel);
  delay(200);
}
