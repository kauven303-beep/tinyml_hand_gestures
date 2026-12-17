/*
  TinyML Gestures - Step 3: On-device gesture classifier
  ------------------------------------------------------
  Press the button (or send 'r' over Serial), do a gesture, and the ESP32
  classifies it with an int8 neural network running on TensorFlow Lite Micro.
  Shows the result on the OLED and prints probabilities + timing to Serial.

  Needs these files in this folder (made by the training notebook):
    model_data.h      - the trained model as a C array
    gesture_config.h  - gesture names + window settings
    mpu6050.h         - MPU6050 driver (already here)

  Wiring: same as the collection sketch (MPU6050 + OLED on I2C 21/22, button on 18).

  Libraries (Arduino Library Manager):
    - Chirale_TensorFlowLite
    - Adafruit SSD1306 + Adafruit GFX
  Board: "ESP32 Dev Module"
*/

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "mpu6050.h"
#include "gesture_config.h"
#include "model_data.h"

// ---------- CONFIG ----------
#define BUTTON_PIN      18
#define SDA_PIN         21
#define SCL_PIN         22
#define OLED_ADDR       0x3C
const float CONFIDENCE_THRESHOLD = 0.60f;   // below this -> "unsure"
constexpr int kTensorArenaSize = 40 * 1024; // working memory for the model
// -----------------------------

Adafruit_SSD1306 display(128, 64, &Wire, -1);
bool oledOk = false;

// TensorFlow Lite Micro objects
alignas(16) static uint8_t tensorArena[kTensorArenaSize];
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Only register the ops this model actually uses (saves flash + RAM).
// These 7 match what the training notebook exports.
static tflite::MicroMutableOpResolver<7> resolver;

float window[WINDOW_LEN][NUM_AXES];

// ---------------- OLED helpers ----------------
void oled(const char* big, const char* small1 = "", const char* small2 = "") {
  if (!oledOk) return;
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(2);
  display.setCursor(0, 4);
  display.println(big);
  display.setTextSize(1);
  display.setCursor(0, 40);
  display.println(small1);
  display.setCursor(0, 52);
  display.println(small2);
  display.display();
}

void halt(const char* msg) {
  Serial.printf("ERROR: %s\n", msg);
  oled("Error", msg);
  while (true) delay(1000);
}

// ---------------- Model setup ----------------
void setupModel() {
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) halt("Model schema mismatch");

  resolver.AddConv2D();
  resolver.AddExpandDims();
  resolver.AddFullyConnected();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddReshape();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter staticInterpreter(model, resolver, tensorArena, kTensorArenaSize);
  interpreter = &staticInterpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) halt("AllocateTensors failed (arena too small?)");

  input  = interpreter->input(0);
  output = interpreter->output(0);

  if (input->type != kTfLiteInt8) halt("Expected int8 input");
  if (input->dims->data[1] != WINDOW_LEN || input->dims->data[2] != NUM_AXES)
    halt("Input shape doesn't match gesture_config.h");

  Serial.println("---------- Model info ----------");
  Serial.printf("Model size:        %.1f KB\n", g_model_len / 1024.0);
  Serial.printf("Tensor arena used: %.1f KB of %.1f KB\n",
                interpreter->arena_used_bytes() / 1024.0, kTensorArenaSize / 1024.0);
  Serial.printf("Input:  %d x %d int8 (scale %.6f, zero point %d)\n",
                WINDOW_LEN, NUM_AXES, input->params.scale, input->params.zero_point);
  Serial.printf("Gestures: ");
  for (int i = 0; i < NUM_GESTURES; i++) Serial.printf("%s ", GESTURE_LABELS[i]);
  Serial.println("\n--------------------------------");
}

// ---------------- Recording ----------------
// Same countdown + timing as the collection sketch, so the data looks the same
void recordWindow() {
  for (int i = 3; i >= 1; i--) {
    char buf[8];
    snprintf(buf, sizeof(buf), "%d...", i);
    oled(buf, "Get ready");
    delay(400);
  }
  oled("GO!", "Do the gesture now");

  const uint32_t periodUs = 1000000UL / SAMPLE_HZ;
  float ax, ay, az, gx, gy, gz;
  uint32_t next = micros();
  for (int i = 0; i < WINDOW_LEN; i++) {
    while ((int32_t)(micros() - next) < 0) { }
    next += periodUs;
    if (!mpu::read(ax, ay, az, gx, gy, gz)) { ax = ay = az = gx = gy = gz = 0; }
    window[i][0] = ax; window[i][1] = ay; window[i][2] = az;
    window[i][3] = gx; window[i][4] = gy; window[i][5] = gz;
  }
}

// ---------------- Inference ----------------
void classify() {
  // 1. Normalize exactly like the notebook, then quantize float -> int8
  const float scale = input->params.scale;
  const int zp = input->params.zero_point;
  int8_t* in = input->data.int8;
  for (int i = 0; i < WINDOW_LEN; i++) {
    for (int a = 0; a < NUM_AXES; a++) {
      float v = window[i][a] / (a < 3 ? ACCEL_SCALE : GYRO_SCALE);
      int q = (int)lroundf(v / scale) + zp;
      in[i * NUM_AXES + a] = (int8_t)constrain(q, -128, 127);
    }
  }

  // 2. Run the model and time it
  uint32_t t0 = micros();
  if (interpreter->Invoke() != kTfLiteOk) { Serial.println("Invoke failed"); return; }
  uint32_t inferenceUs = micros() - t0;

  // 3. Dequantize outputs int8 -> probability, find the best
  float probs[NUM_GESTURES];
  int best = 0;
  for (int i = 0; i < NUM_GESTURES; i++) {
    probs[i] = (output->data.int8[i] - output->params.zero_point) * output->params.scale;
    if (probs[i] > probs[best]) best = i;
  }

  // 4. Report
  Serial.printf("Inference: %.2f ms | ", inferenceUs / 1000.0);
  for (int i = 0; i < NUM_GESTURES; i++) Serial.printf("%s %.0f%%  ", GESTURE_LABELS[i], probs[i] * 100);
  Serial.println();

  char line1[24], line2[24];
  snprintf(line1, sizeof(line1), "%.0f%% confident", probs[best] * 100);
  snprintf(line2, sizeof(line2), "%.2f ms inference", inferenceUs / 1000.0);
  if (probs[best] >= CONFIDENCE_THRESHOLD) {
    Serial.printf(">> %s\n", GESTURE_LABELS[best]);
    oled(GESTURE_LABELS[best], line1, line2);
  } else {
    Serial.println(">> unsure");
    oled("unsure?", line1, line2);
  }
}

// ---------------- Arduino ----------------
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\nTinyML Gesture Classifier");

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  oledOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);

  if (!mpu::begin()) halt("MPU6050 not found");
  setupModel();

  Serial.println("Press the button or send 'r' to classify a gesture.");
  oled("Ready", "Press button,", "then do a gesture");
}

void loop() {
  bool trigger = false;
  if (digitalRead(BUTTON_PIN) == LOW) {
    delay(30);
    if (digitalRead(BUTTON_PIN) == LOW) {
      trigger = true;
      while (digitalRead(BUTTON_PIN) == LOW) delay(5);
    }
  }
  if (Serial.available() && Serial.read() == 'r') trigger = true;

  if (trigger) {
    recordWindow();
    classify();
  }
}
