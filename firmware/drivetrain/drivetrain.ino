// Drivetrain firmware for Arduino Uno R4. Speaks the serial protocol used by
// robot/subsystems/drivetrain/drivetrain_io.py:
//   laptop -> Arduino:  "R"          zero encoder ticks
//                       "S <hz>"     stream telemetry at <hz> (0 = off)
//                       "V <l> <r>"  wheel speed targets in rad/s
//   Arduino -> laptop:  "E <t_ms> <left_ticks> <right_ticks> <left_rad_s> <right_rad_s> <status>"
//                       status: 0 = driving, 1 = stopped by command timeout
// Motors stop if no "V" arrives within CMD_TIMEOUT_MS.

// ===================== CONFIG: edit to match the robot =====================

// Motor driver. Uncomment exactly one.
#define DRIVER_ADAFRUIT_SHIELD_V2   // Adafruit Motor Shield V2 (I2C)
// #define DRIVER_PWM_DIR           // L298N / TB6612 style: PWM pin + IN1/IN2 per motor

// Adafruit shield: which terminal block each motor is on (1-4).
const uint8_t LEFT_MOTOR_PORT  = 1;
const uint8_t RIGHT_MOTOR_PORT = 2;

// PWM/DIR driver pins (only used with DRIVER_PWM_DIR).
const uint8_t PIN_LEFT_PWM = 9,  PIN_LEFT_IN1 = 7,  PIN_LEFT_IN2 = 8;
const uint8_t PIN_RIGHT_PWM = 10, PIN_RIGHT_IN1 = 11, PIN_RIGHT_IN2 = 12;

// Encoder pins. A channels must be interrupt-capable (2 and 3 work on the R4).
const uint8_t PIN_LEFT_ENC_A = 2, PIN_LEFT_ENC_B = 4;
const uint8_t PIN_RIGHT_ENC_A = 3, PIN_RIGHT_ENC_B = 5;

// Flip these if a wheel spins backwards or its ticks count the wrong way.
const bool LEFT_MOTOR_INVERT  = false;
const bool RIGHT_MOTOR_INVERT = true;   // mirrored motor on the right side
const bool LEFT_ENC_INVERT    = false;
const bool RIGHT_ENC_INVERT   = true;

// Encoder ticks per wheel revolution (x2 decoding: counts both edges of A).
const float TICKS_PER_REV = 135.0;

// Speed command (rad/s) that maps to full motor power. main.py sends 200 rad/s
// for a single held key, so 200 = full speed on W.
const float FULL_SPEED_RAD_S = 200.0;

// Cap on motor power, 0-255. Lower it for gentler testing.
const int MAX_PWM = 200;

const unsigned long CMD_TIMEOUT_MS = 500;

// ===========================================================================

#include <Arduino.h>

#ifdef DRIVER_ADAFRUIT_SHIELD_V2
#include <Wire.h>
#include <Adafruit_MotorShield.h>
Adafruit_MotorShield shield;
Adafruit_DCMotor *leftMotor;
Adafruit_DCMotor *rightMotor;
#endif

volatile long leftTicks = 0;
volatile long rightTicks = 0;

float leftTarget = 0, rightTarget = 0;
unsigned long lastCmdMs = 0;
bool timedOut = true;

unsigned long streamPeriodMs = 0;
unsigned long lastStreamMs = 0;
long lastLeftTicks = 0, lastRightTicks = 0;

char lineBuf[64];
uint8_t lineLen = 0;

void leftIsr() {
  bool a = digitalRead(PIN_LEFT_ENC_A), b = digitalRead(PIN_LEFT_ENC_B);
  int d = (a == b) ? 1 : -1;
  leftTicks += LEFT_ENC_INVERT ? -d : d;
}

void rightIsr() {
  bool a = digitalRead(PIN_RIGHT_ENC_A), b = digitalRead(PIN_RIGHT_ENC_B);
  int d = (a == b) ? 1 : -1;
  rightTicks += RIGHT_ENC_INVERT ? -d : d;
}

int toPwm(float radPerSec) {
  float p = radPerSec / FULL_SPEED_RAD_S * 255.0;
  if (p > MAX_PWM) p = MAX_PWM;
  if (p < -MAX_PWM) p = -MAX_PWM;
  return (int)p;
}

#ifdef DRIVER_ADAFRUIT_SHIELD_V2
void driveMotor(Adafruit_DCMotor *m, int pwm, bool invert) {
  if (invert) pwm = -pwm;
  if (pwm == 0) {
    m->setSpeed(0);
    m->run(RELEASE);
  } else {
    m->setSpeed(abs(pwm));
    m->run(pwm > 0 ? FORWARD : BACKWARD);
  }
}
void setMotors(int l, int r) {
  driveMotor(leftMotor, l, LEFT_MOTOR_INVERT);
  driveMotor(rightMotor, r, RIGHT_MOTOR_INVERT);
}
#else
void driveMotor(uint8_t pwmPin, uint8_t in1, uint8_t in2, int pwm, bool invert) {
  if (invert) pwm = -pwm;
  digitalWrite(in1, pwm > 0 ? HIGH : LOW);
  digitalWrite(in2, pwm < 0 ? HIGH : LOW);
  analogWrite(pwmPin, abs(pwm));
}
void setMotors(int l, int r) {
  driveMotor(PIN_LEFT_PWM, PIN_LEFT_IN1, PIN_LEFT_IN2, l, LEFT_MOTOR_INVERT);
  driveMotor(PIN_RIGHT_PWM, PIN_RIGHT_IN1, PIN_RIGHT_IN2, r, RIGHT_MOTOR_INVERT);
}
#endif

void handleLine(char *line) {
  char *cmd = strtok(line, " \t\r");
  if (!cmd) return;

  if (strcmp(cmd, "R") == 0) {
    noInterrupts();
    leftTicks = rightTicks = 0;
    interrupts();
    lastLeftTicks = lastRightTicks = 0;
  } else if (strcmp(cmd, "S") == 0) {
    char *hz = strtok(NULL, " \t\r");
    float f = hz ? atof(hz) : 0;
    streamPeriodMs = (f > 0) ? (unsigned long)(1000.0 / f) : 0;
  } else if (strcmp(cmd, "V") == 0) {
    char *l = strtok(NULL, " \t\r");
    char *r = strtok(NULL, " \t\r");
    if (l && r) {
      leftTarget = atof(l);
      rightTarget = atof(r);
      lastCmdMs = millis();
      timedOut = false;
      setMotors(toPwm(leftTarget), toPwm(rightTarget));
    }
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

void sendTelemetry(unsigned long now) {
  noInterrupts();
  long l = leftTicks, r = rightTicks;
  interrupts();

  float dt = (now - lastStreamMs) / 1000.0;
  float radPerTick = 2.0 * PI / TICKS_PER_REV;
  float lVel = dt > 0 ? (l - lastLeftTicks) * radPerTick / dt : 0;
  float rVel = dt > 0 ? (r - lastRightTicks) * radPerTick / dt : 0;
  lastLeftTicks = l;
  lastRightTicks = r;
  lastStreamMs = now;

  Serial.print("E ");
  Serial.print(now);       Serial.print(' ');
  Serial.print(l);         Serial.print(' ');
  Serial.print(r);         Serial.print(' ');
  Serial.print(lVel, 3);   Serial.print(' ');
  Serial.print(rVel, 3);   Serial.print(' ');
  Serial.println(timedOut ? 1 : 0);
}

void setup() {
  Serial.begin(115200);

#ifdef DRIVER_ADAFRUIT_SHIELD_V2
  if (!shield.begin()) {
    // Shield not found on I2C: blink the LED fast forever.
    pinMode(LED_BUILTIN, OUTPUT);
    while (true) {
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      delay(100);
    }
  }
  leftMotor = shield.getMotor(LEFT_MOTOR_PORT);
  rightMotor = shield.getMotor(RIGHT_MOTOR_PORT);
#else
  pinMode(PIN_LEFT_PWM, OUTPUT); pinMode(PIN_LEFT_IN1, OUTPUT); pinMode(PIN_LEFT_IN2, OUTPUT);
  pinMode(PIN_RIGHT_PWM, OUTPUT); pinMode(PIN_RIGHT_IN1, OUTPUT); pinMode(PIN_RIGHT_IN2, OUTPUT);
#endif
  setMotors(0, 0);

  pinMode(PIN_LEFT_ENC_A, INPUT_PULLUP); pinMode(PIN_LEFT_ENC_B, INPUT_PULLUP);
  pinMode(PIN_RIGHT_ENC_A, INPUT_PULLUP); pinMode(PIN_RIGHT_ENC_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_LEFT_ENC_A), leftIsr, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_RIGHT_ENC_A), rightIsr, CHANGE);

  lastStreamMs = millis();
}

void loop() {
  readSerial();
  unsigned long now = millis();

  if (!timedOut && now - lastCmdMs > CMD_TIMEOUT_MS) {
    timedOut = true;
    leftTarget = rightTarget = 0;
    setMotors(0, 0);
  }

  if (streamPeriodMs > 0 && now - lastStreamMs >= streamPeriodMs) {
    sendTelemetry(now);
  }
}
