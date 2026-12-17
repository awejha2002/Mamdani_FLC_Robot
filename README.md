# Fuzzy Logic Mobile Robot Navigation & Obstacle Avoidance

A Python simulation of a differential-drive mobile robot navigating toward a target in dynamic environments. The control architecture switches between a **Tracking Fuzzy Logic Controller (TFLC)** for goal-seeking and an **Obstacle Avoidance Fuzzy Logic Controller (OAFLC)** for reactive collision avoidance, visualized in real time using Matplotlib.

## 🚀 Features

* **Dual Fuzzy Logic Architecture:**
  * **TFLC (Tracking):** Uses triangular membership functions and weighted-average defuzzification to compute wheel velocities based on target distance and heading error.
  * **OAFLC (Obstacle Avoidance):** Uses trapezoidal membership functions to reactively steer around obstacles detected by simulated sonar sensors.
  * **Behavior Switching:** Automatically toggles between Tracking (`T`) and Avoidance (`A`) modes when an obstacle enters the `0.7 m` safety threshold.
* **Differential-Drive Kinematics:** Models unicycle robot motion with Euler integration, angle normalization, and physical wheel-speed clamping.
* **Simulated Ray-Casting Sensors:** Emulates Left, Front, and Right ultrasonic sensors (`3.0 m` max range) capable of detecting both circular and rectangular geometries.
* **Dynamic Environment & Visualization:** Supports both static and moving obstacles with a real-time `FuncAnimation` plot displaying trajectory history, active control mode, and live telemetry.

## 🛠️ Dependencies

* Python 3.7+
* `numpy`
* `matplotlib`

Install the required packages via pip:
```bash
pip install numpy matplotlib
```

## 💻 Usage

Run the simulation directly from your terminal:
```bash
python main.py
```
*(Replace `main.py` with your actual script filename.)*

## ⚙️ Simulation Parameters

You can customize the environment and robot dynamics inside `run_realtime()`:
* **Robot Specs:** Radius (`0.12 m`), wheelbase (`0.3 m`), and max wheel speed (`1.0 m/s`).
* **Environment:** Add or modify `CircleObstacle` and `RectObstacle` instances with custom `(vx, vy)` velocity vectors to test dynamic avoidance scenarios.
* **Switching Threshold:** Adjust the `0.7 m` proximity trigger to make obstacle avoidance more or less conservative.
