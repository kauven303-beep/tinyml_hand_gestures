// Minimal MPU6050 driver - talks to the chip's registers directly over I2C.
// No external library needed. Register numbers come from the MPU-6000/6050
// Register Map datasheet.
#pragma once
#include <Wire.h>

namespace mpu {

const uint8_t ADDR          = 0x68;  // 0x69 if the AD0 pin is pulled high
const uint8_t REG_SMPLRT    = 0x19;
const uint8_t REG_CONFIG    = 0x1A;  // digital low-pass filter
const uint8_t REG_GYRO_CFG  = 0x1B;
const uint8_t REG_ACCEL_CFG = 0x1C;
const uint8_t REG_ACCEL_OUT = 0x3B;  // 14 bytes: accel XYZ, temp, gyro XYZ
const uint8_t REG_PWR_MGMT  = 0x6B;
const uint8_t REG_WHO_AM_I  = 0x75;

// Full-scale ranges we configure below
const float ACCEL_LSB_PER_G   = 8192.0f;  // +-4 g
const float GYRO_LSB_PER_DPS  = 65.5f;    // +-500 deg/s

inline void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

inline uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(ADDR, (uint8_t)1);
  return Wire.available() ? Wire.read() : 0xFF;
}

// Returns true if the chip answered
inline bool begin() {
  uint8_t who = readReg(REG_WHO_AM_I);
  // Genuine MPU6050 returns 0x68; some clones return 0x70, 0x72 or 0x98
  if (who == 0xFF || who == 0x00) return false;
  writeReg(REG_PWR_MGMT, 0x00);   // wake up (chip starts in sleep mode)
  delay(100);
  writeReg(REG_CONFIG, 0x03);     // ~44 Hz low-pass filter (smooths noise)
  writeReg(REG_SMPLRT, 0x00);
  writeReg(REG_GYRO_CFG, 0x08);   // +-500 deg/s
  writeReg(REG_ACCEL_CFG, 0x08);  // +-4 g
  return true;
}

// Reads accel (g) and gyro (deg/s). Returns false on I2C error.
inline bool read(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  Wire.beginTransmission(ADDR);
  Wire.write(REG_ACCEL_OUT);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(ADDR, (uint8_t)14) != 14) return false;

  int16_t raw[7];
  for (int i = 0; i < 7; i++) {
    uint8_t hi = Wire.read();          // read high byte first (big-endian)
    uint8_t lo = Wire.read();          // separate statements: C++ doesn't
    raw[i] = (int16_t)((hi << 8) | lo); // guarantee order inside one expression
  }

  ax = raw[0] / ACCEL_LSB_PER_G;
  ay = raw[1] / ACCEL_LSB_PER_G;
  az = raw[2] / ACCEL_LSB_PER_G;
  // raw[3] is temperature - not used
  gx = raw[4] / GYRO_LSB_PER_DPS;
  gy = raw[5] / GYRO_LSB_PER_DPS;
  gz = raw[6] / GYRO_LSB_PER_DPS;
  return true;
}

}  // namespace mpu
