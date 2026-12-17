# TinyML Gesture Recognition on ESP32

Recognize hand gestures (wave, punch, circle, …) with a neural network that runs
**entirely on an ESP32**, with no WiFi and no cloud. Motion comes from an MPU6050
accelerometer + gyroscope, the model is trained in TensorFlow/Keras, quantized
to int8, and runs on-device with TensorFlow Lite Micro.

```
MPU6050 ──I2C──> ESP32 ──> int8 1D-CNN (TFLite Micro) ──> "wave  94%" on OLED
```

## Project layout

| Folder | What it does |
|---|---|
| `1_collect/gesture_collect/` | ESP32 sketch: records 1.5 s gesture windows and streams them over Serial |
| `1_collect/collect.py` | Python script: saves labeled recordings to `data/<gesture>/*.csv` |
| `2_train/train_gestures.ipynb` | Jupyter notebook: train → evaluate → int8 quantize → export C header |
| `3_deploy/gesture_classifier/` | ESP32 sketch: runs the model on-device and shows the result |

---

## Parts

- ESP32 dev board. WiFi isn't used, so a board with WiFi power problems is fine for this project.
- MPU6050 board (GY-521)
- 0.96" I2C OLED (optional but nice for demos)
- Push button
- Breadboard + jumper wires (**long** wires for the MPU6050 so you can move it)

## Wiring

The MPU6050 and the OLED share the same I2C bus, so their SDA/SCL go to the same pins.

| Part | Pin | ESP32 |
|---|---|---|
| MPU6050 | VCC | 3.3V (+ rail) |
| MPU6050 | GND | GND (– rail) |
| MPU6050 | SDA | GPIO 21 |
| MPU6050 | SCL | GPIO 22 |
| OLED | VCC / GND / SDA / SCL | 3.3V / GND / GPIO 21 / GPIO 22 |
| Button | one leg / diagonal leg | GPIO 18 / GND |

Leave the MPU6050's XDA, XCL, AD0 and INT pins unconnected.

**Mounting tip:** tape the MPU6050 to something you hold, like a small breadboard,
a ruler or the back of your hand, **always in the same orientation**. The model
learns that orientation, so changing it later will confuse it.

---

## Step 0: Install software

**Arduino IDE → Library Manager**
- `Chirale_TensorFlowLite`
- `Adafruit SSD1306` and `Adafruit GFX Library`

**Python** (in a terminal):
```bash
pip install tensorflow scikit-learn matplotlib pyserial jupyter
```
If pip can't find TensorFlow, your Python version is probably too new for it.
Make a virtual environment with a supported version (e.g. Python 3.11 or 3.12):
```bash
python3.11 -m venv venv && source venv/bin/activate
pip install tensorflow scikit-learn matplotlib pyserial jupyter
```

**Test the pipeline first (optional):** open the notebook, set
`USE_SYNTHETIC_DATA = True`, and run all cells. It trains on fake data so you can
check that everything installs and exports before you collect anything. Set it back to `False` after.

---

## Step 1: Collect data

1. Upload `1_collect/gesture_collect/gesture_collect.ino`.
2. **Close the Arduino Serial Monitor** (only one program can use the port).
3. In a terminal, from the `1_collect` folder, record each gesture:
   ```bash
   python collect.py --port /dev/cu.usbserial-0001 --label wave   --count 50
   python collect.py --port /dev/cu.usbserial-0001 --label punch  --count 50
   python collect.py --port /dev/cu.usbserial-0001 --label circle --count 50
   python collect.py --port /dev/cu.usbserial-0001 --label idle   --count 50
   ```
   Press **Enter** → the OLED counts down 3-2-1 → **GO!** → do the gesture within 1.5 s.
   (Add `--button` to trigger with the breadboard button instead.)

**Tips for good data (this matters more than the model!):**
- **Include `idle`**: hold still or make small random movements. It teaches
  the model what "no gesture" looks like.
- Vary each gesture slightly: faster/slower, bigger/smaller, start a bit early or late.
- Record in 2–3 sessions instead of all at once.
- Pick gestures that move in **clearly different directions**.
- If you mess one up, delete that CSV file.

## Step 2: Train

```bash
cd 2_train
jupyter notebook train_gestures.ipynb
```
Run all cells. Look at:
- **The example plots**: does each gesture look different?
- **The confusion matrix**: which gestures get mixed up?
- **Int8 accuracy**: should be within a couple % of the float accuracy.

The last cells write `model_data.h` and `gesture_config.h` into
`3_deploy/gesture_classifier/`.

## Step 3: Deploy

1. Open `3_deploy/gesture_classifier/gesture_classifier.ino` and upload it.
2. Open the Serial Monitor (115200). You'll see model size and memory use.
3. Press the button, do a gesture, and the OLED shows the prediction, confidence and inference time.

---

## Measure your results (for your README / resume)

Fill this table in. Real numbers make the project credible:

| Metric | Where it comes from | Your result |
|---|---|---|
| Test accuracy (float) | Notebook, section 6 | |
| Test accuracy (int8) | Notebook, section 8 | |
| **Real-world accuracy** | Do each gesture 20× on the device, count correct | |
| Model size | Serial Monitor on boot | |
| RAM used (tensor arena) | Serial Monitor on boot | |
| Inference time | Serial Monitor after each gesture | |
| Parameters | Notebook summary | |

The **real-world accuracy** is the most honest number. It's usually lower than test
accuracy, and explaining why (orientation, speed, different sessions) is a great
interview answer.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `MPU6050 not found` | Check SDA→21, SCL→22, 3.3V and GND. Some boards use address 0x69: change `ADDR` in `mpu6050.h`. |
| `collect.py` says port busy | Close the Arduino Serial Monitor. |
| `Bad recording (0 rows)` | Wrong port, or the sketch isn't uploaded. Check the port name in Arduino's Tools → Port. |
| `AllocateTensors failed` | Increase `kTensorArenaSize` in the classifier (e.g. 60 KB). |
| `Input shape doesn't match` | Re-run the notebook so `gesture_config.h` matches your model. |
| Library compile errors | Update the ESP32 board package and the library. If it still fails, try the `TensorFlowLite_ESP32` library and change `#include <Chirale_TensorFlowLite.h>` to `#include <TensorFlowLite_ESP32.h>`. |
| Wrong predictions | More data (50+ per gesture), keep the sensor orientation the same as during collection, check the plots for bad recordings. |
| Always predicts one gesture | Classes may be unbalanced (record about the same number of each) or you need an `idle` class. |

---

## Upgrade ideas

1. **No button (continuous detection):** keep a rolling 1.5 s buffer and run the
   model whenever motion crosses a threshold. This makes it feel like a real product.
2. **Compare model sizes:** try fewer filters and plot accuracy vs. size vs. inference time.
3. **Power measurement:** measure current during inference vs. idle, and estimate battery life.
4. **Control something:** gestures switch LEDs, change OLED screens, or send BLE keyboard commands.
5. **Port to ESP-IDF** with Espressif's `esp-tflite-micro` component (uses ESP-NN optimized kernels).

## How it works (interview cheat sheet)

- **Sampling:** 50 Hz × 1.5 s = 75 samples × 6 axes, timed with `micros()` so spacing is exact.
- **Driver:** the MPU6050 is configured by writing its registers directly (wake, ±4 g, ±500 °/s, low-pass filter).
- **Preprocessing:** fixed scaling (accel / 4, gyro / 500) so the ESP32 does the exact same math as training.
- **Model:** 3 × Conv1D layers + global average pooling + dense layers (~6k parameters).
- **Quantization:** post-training full-integer int8 using a representative dataset. Inputs are quantized on-device with the model's `scale` and `zero_point`.
- **Runtime:** TensorFlow Lite Micro with a `MicroMutableOpResolver` that registers only the 7 ops the model uses, and a static tensor arena (no dynamic memory allocation).
