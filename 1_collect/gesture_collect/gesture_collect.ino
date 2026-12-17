/*
  TinyML Gestures - Step 1: Data collection
  -----------------------------------------
  Records one gesture window from the MPU6050 each time you press the button
  (or when the Python script sends 'r'), and prints it over Serial as CSV.

  Wiring (I2C bus shared with the OLED):
    MPU6050 VCC -> 3.3V   GND -> GND   SDA -> GPIO 21   SCL -> GPIO 22
    OLED (optional)       same SDA/SCL, address 0x3C
    Button                GPIO 18 and GND

  Window: 75 samples at 50 Hz = 1.5 seconds, 6 values per sample.
  These numbers MUST match the training notebook and the classifier sketch.

  Libraries: Adafruit SSD1306 + Adafruit GFX (only for the optional OLED)
*/

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "mpu6050.h"

// ---------- CONFIG (keep in sync with training + classifier) ----------
#define SAMPLE_HZ    50
#define WINDOW_LEN   75            // samples per gesture (1.5 s)
#define BUTTON_PIN   18
#define SDA_PIN      21
#define SCL_PIN      22
#define OLED_ADDR    0x3C
// ----------------------------------------------------------------------

Adafruit_SSD1306 display(128, 64, &Wire, -1);
bool oledOk = false;
int captureCount = 0;

void oled(const char* line1, const char* line2 = "", int size1 = 2) {
  if (!oledOk) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(size1);
  display.setCursor(0, 8);
  display.println(line1);
  display.setTextSize(1);
  display.setCursor(0, 48);
  display.println(line2);
  display.display();
}

void recordWindow() {
  // Short countdown so you can get ready
  for (int i = 3; i >= 1; i--) {
    char buf[8];
    snprintf(buf, sizeof(buf), "%d...", i);
    oled(buf, "Get ready");
    delay(400);
  }
  oled("GO!", "Do the gesture now");

  const uint32_t periodUs = 1000000UL / SAMPLE_HZ;
  float ax, ay, az, gx, gy, gz;

  Serial.println("#START");
  Serial.println("ax,ay,az,gx,gy,gz");
  uint32_t next = micros();
  for (int i = 0; i < WINDOW_LEN; i++) {
    while ((int32_t)(micros() - next) < 0) { }   // wait for exact sample time
    next += periodUs;
    if (!mpu::read(ax, ay, az, gx, gy, gz)) { ax = ay = az = gx = gy = gz = 0; }
    Serial.printf("%.4f,%.4f,%.4f,%.2f,%.2f,%.2f\n", ax, ay, az, gx, gy, gz);
  }
  Serial.println("#END");

  captureCount++;
  char buf[24];
  snprintf(buf, sizeof(buf), "Saved #%d", captureCount);
  oled("Done", buf);
}

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);            // fast I2C (400 kHz)
  pinMode(BUTTON_PIN, INPUT_PULLUP);

  oledOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);

  if (!mpu::begin()) {
    Serial.println("# ERROR: MPU6050 not found - check wiring");
    oled("No MPU", "Check wiring");
    while (true) delay(1000);
  }
  Serial.println("# Ready. Press the button or send 'r' to record a gesture.");
  oled("Ready", "Press button to record");
}

void loop() {
  bool trigger = false;

  if (digitalRead(BUTTON_PIN) == LOW) {          // button pressed
    delay(30);                                    // simple debounce
    if (digitalRead(BUTTON_PIN) == LOW) {
      trigger = true;
      while (digitalRead(BUTTON_PIN) == LOW) delay(5);   // wait for release
    }
  }
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 'r') trigger = true;
  }

  if (trigger) recordWindow();
}
