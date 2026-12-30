# Face Recognition Attendance System

A Flask web app that registers students from a webcam photo and marks attendance by recognising their face.

## Features

- Register a student with a webcam capture and basic details
- Mark attendance by matching a live capture against registered faces
- Search registered students from an admin page

## Built with

Python, Flask, `face_recognition` (dlib), NumPy, Pillow and Bootstrap. Data is stored in local JSON files.

## Setup

```bash
git clone https://github.com/Sachin0091/Face-Recognition-Attendence-System.git
cd Face-Recognition-Attendence-System
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export ADMIN_PASSWORD="choose_a_long_password"
python app.py
```

Installing `face_recognition` compiles dlib, which needs CMake and a C++ compiler. Open <http://127.0.0.1:5000>.

Registering and searching students needs a login: user `admin` and the password you set. If `ADMIN_PASSWORD` is not set, the app prints a random one each time it starts. The attendance scanner needs no login.

## How matching works

Each registered face is stored as a 128-value encoding. A capture is compared with every stored encoding, and the closest one counts as a match if its distance is below 0.50.

## Limitations

This is a learning project, not a production system.

- There is one shared admin login and no HTTPS, so run it only on your own machine.
- There is no liveness check, so a photo of a student may be accepted.
- Photos, contact details and face encodings are stored unencrypted. Get consent before registering anyone.
