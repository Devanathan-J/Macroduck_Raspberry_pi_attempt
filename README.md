# XGO Duck – Raspberry Pi Runtime

A Raspberry Pi 4-based runtime for the XGO Duck quadruped robot, combining Python-based robot control, motion execution, servo management, IMU feedback, and browser-based interfaces.

This repository contains the runtime software, motion models, calibration data, and web assets used to operate and interact with the robot.

## Overview

The project is organized into three main components:

- **Python Runtime:** Robot control, motion execution, servo communication, sensor feedback, and recovery logic.
- **Web Interface:** Browser-based control panel with gamepad and mobile-friendly interfaces.
- **Motion Models:** ONNX models for walking and additional robot actions.

## Features

### 1. Robot Control
- Python-based robot runtime.
- Physical robot control and motor communication.
- Motion and heading control.
- Controller and gamepad support.
- Motor calibration and runtime gain configuration.

### 2. Motion System
The repository includes ONNX motion models for:

- Walking
- Getting up
- Sitting and standing
- Picking actions
- Ball kicking (left and right)
- Roller motion
- Roulade motion

### 3. Sensor Integration
- MPU6050 IMU integration.
- IMU sensor fusion.
- Heading estimation.
- Sensor calibration.
- Motion feedback and recovery mechanisms.

### 4. Web Interface
The `assets/` directory contains the browser-based interface.

Features include:
- Main control interface.
- Gamepad controls.
- Mobile-friendly controls.
- Mobile fullscreen support.
- Servo configuration and visualization.
- Multilingual interface support.

### 5. Calibration and Feedback
- Servo calibration.
- Motor calibration.
- MPU6050 calibration.
- Servo feedback logging.
- Stall detection and recovery.
- Bridge recovery mechanisms.

## Hardware

Primary development platform:

- Raspberry Pi 4
- XGO Duck quadruped robot
- STS3215 servo motors
- MPU6050 IMU sensor

Additional hardware and connections depend on the robot configuration.

## Project Structure

```text
xgoduck_runtime_arduino/
│
├── assets/
│   ├── index.html
│   ├── mobile.html
│   ├── gamepad.html
│   ├── servo.html
│   ├── *.js
│   ├── *.css
│   └── images and web assets
│
├── data/
│   └── servo-feedback.log
│
├── python/
│   ├── main.py
│   ├── controller.py
│   ├── physical.py
│   ├── gamepad.py
│   ├── heading.py
│   ├── mpu_fusion.py
│   ├── policy.py
│   ├── recovery.py
│   ├── motion_feedback.py
│   ├── runtime_gains.py
│   ├── servo_feedback_log.py
│   ├── calibration.json
│   ├── motor_calib.json
│   ├── mpu6050_cal.json
│   ├── requirements.txt
│   └── ONNX motion models
│
├── .dockerignore
├── .gitignore
├── app.yaml
├── README.md
└── version.txt
```

## Software Setup

### 1. Clone the repository

```bash
git clone https://github.com/Devanathan-J/Macroduck_Raspberry_pi_attempt.git
cd Macroduck_Raspberry_pi_attempt
```

### 2. Create a Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r python/requirements.txt
```

### 4. Hardware Configuration

Before running the runtime, verify:

- Servo motor connections and IDs.
- Motor direction and calibration values.
- IMU connections and calibration.
- Raspberry Pi hardware interfaces.
- Required permissions and dependencies.

Refer to the Python configuration and calibration files before operating the physical robot.

## Important Directories

| Directory | Purpose |
|---|---|
| `python/` | Robot runtime and motion logic |
| `assets/` | Web interface and frontend resources |
| `data/` | Runtime feedback logs |

## Development Notes

- Calibration files contain hardware-specific configuration.
- ONNX files contain motion models used by the runtime.
- Servo feedback logs can help diagnose motor behavior.
- Hardware configurations may need adjustment when changing robot components.

## Disclaimer

This project is intended for development and experimentation with the XGO Duck robot.

Test new motion configurations carefully. Keep the robot in a safe environment during physical testing.

## Repository

GitHub: https://github.com/Devanathan-J/Macroduck_Raspberry_pi_attempt

