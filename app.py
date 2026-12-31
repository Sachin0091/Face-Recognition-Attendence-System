# app.py
"""
Advance College — Face Attendance (full version)
Backend: Flask + face_recognition
Stores: students.json, encodings.json, attendance.json
"""

import os, re, json, base64, hmac, secrets
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
import face_recognition
import numpy as np
from PIL import Image
from io import BytesIO

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
# Only answer requests addressed to this machine. This stops a website from
# reaching the app through DNS rebinding.
app.config["TRUSTED_HOSTS"] = ["localhost", "127.0.0.1"]

# Everything except the home page and the attendance scanner needs this login.
ADMIN_USER = "admin"
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")
if not ADMIN_PASSWORD:
    ADMIN_PASSWORD = secrets.token_urlsafe(12)
    print(f"ADMIN_PASSWORD is not set. For this run, sign in as '{ADMIN_USER}' with: {ADMIN_PASSWORD}", flush=True)

PUBLIC_ENDPOINTS = {"index", "attendance_page", "api_attendance", "static"}

@app.before_request
def require_login():
    if request.endpoint is None or request.endpoint in PUBLIC_ENDPOINTS:
        return None
    auth = request.authorization
    if auth and auth.type == "basic":
        user_ok = hmac.compare_digest((auth.username or "").encode(), ADMIN_USER.encode())
        password_ok = hmac.compare_digest((auth.password or "").encode(), ADMIN_PASSWORD.encode())
        if user_ok and password_ok:
            return None
    return "Sign in required", 401, {"WWW-Authenticate": 'Basic realm="Attendance admin"'}

# Directories & files
# Student photos live outside "static", because static files need no login.
FACES_DIR = os.path.abspath("faces")
OLD_FACES_DIR = os.path.join("static", "faces")
if os.path.isdir(OLD_FACES_DIR) and not os.path.exists(FACES_DIR):
    os.rename(OLD_FACES_DIR, FACES_DIR)
os.makedirs(FACES_DIR, exist_ok=True)

STUDENTS_FILE = "students.json"
ENCODINGS_FILE = "encodings.json"
ATTENDANCE_FILE = "attendance.json"

def load_json(file):
    if os.path.exists(file):
        with open(file, "r") as f:
            try:
                return json.load(f)
            except:
                return {}
    return {}

def save_json(file, data):
    with open(file, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

students = load_json(STUDENTS_FILE)   # keyed by student_id
encodings = load_json(ENCODINGS_FILE) # keyed by student_id -> list
attendance_log = load_json(ATTENDANCE_FILE) # list of records
if not isinstance(attendance_log, list):
    attendance_log = []

# Utilities
def decode_data_url_to_pil(data_url):
    header, encoded = data_url.split(",", 1)
    data = base64.b64decode(encoded)
    return Image.open(BytesIO(data)).convert("RGB")

# Pages
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register")
def register_page():
    return render_template("register.html")

@app.route("/attendance")
def attendance_page():
    return render_template("attendance.html")

@app.route("/admin")
def admin_page():
    return render_template("admin.html")

def error(message, status=400):
    return jsonify({"status": "error", "msg": message}), status

def check_student(student, image_data):
    """Return an error message, or None if the details are valid."""
    if not student["name"] or not student["id"] or not image_data:
        return "name, student_id and image required"
    if any(len(value) > 40 for value in student.values()):
        return "Fields must be <= 40 characters"
    # The ID becomes a file name, so restrict it to safe characters
    if not re.fullmatch(r"[A-Za-z0-9_-]+", student["id"]):
        return "Student ID may only contain letters, digits, - and _"
    return None

def check_name_and_phone(student):
    if not all(ch.isalpha() or ch.isspace() or ch in "'-" for ch in student["name"]):
        return "Name contains invalid characters"
    if student["phone"] and not student["phone"].isdigit():
        return "Phone must contain digits only"
    return None

# API: register (expects JSON)
@app.route("/api/register", methods=["POST"])
def api_register():
    payload = request.get_json()
    if not payload:
        return error("No JSON payload")

    def field(key):
        return (payload.get(key) or "").strip()

    student = {
        "id": field("student_id"),
        "name": field("name"),
        "class": field("class"),
        "phone": field("phone"),
        "address": field("address"),
    }
    student_id = student["id"]
    image_data = payload.get("image")

    problem = check_student(student, image_data)
    if problem:
        return error(problem)
    # Registering again would replace another student's face and details.
    if student_id in students:
        return error("Student ID is already registered", 409)
    problem = check_name_and_phone(student)
    if problem:
        return error(problem)

    try:
        photo = decode_data_url_to_pil(image_data)
    except Exception:
        return error("Invalid image data")
    try:
        faces_found = face_recognition.face_encodings(np.array(photo))
    except Exception:
        return error("Face processing failed", 500)
    if len(faces_found) == 0:
        return error("No face detected in image")

    # Save the photo only once a face has been found in it
    photo.save(os.path.join(FACES_DIR, f"{student_id}.jpg"), format="JPEG", quality=85)
    student["img"] = f"faces/{student_id}.jpg"
    student["registered_at"] = datetime.utcnow().isoformat()
    encodings[student_id] = faces_found[0].tolist()
    students[student_id] = student
    save_json(ENCODINGS_FILE, encodings)
    save_json(STUDENTS_FILE, students)

    return jsonify({"status": "ok", "registered_at": student["registered_at"]})

# API: attendance (expects JSON image)
@app.route("/api/attendance", methods=["POST"])
def api_attendance():
    payload = request.get_json()
    if not payload:
        return jsonify({"status":"error","msg":"No JSON payload"}), 400

    image_data = payload.get("image")
    if not image_data:
        return jsonify({"status":"error","msg":"image required"}), 400

    try:
        pil = decode_data_url_to_pil(image_data)
        arr = np.array(pil)
        unknown_encs = face_recognition.face_encodings(arr)
        if len(unknown_encs) == 0:
            return jsonify({"status":"no_face"})
        unknown = unknown_encs[0]
    except Exception as e:
        return jsonify({"status":"error","msg":"Invalid image"}), 400

    # find best match
    best_sid = None
    best_dist = 999
    for sid, known_enc in encodings.items():
        try:
            known = np.array(known_enc)
            d = np.linalg.norm(known - unknown)
            if d < best_dist:
                best_dist = float(d)
                best_sid = sid
        except:
            continue

    threshold = 0.50
    if best_sid and best_dist < threshold:
        student = students.get(best_sid, {})
        ts = datetime.utcnow().isoformat()
        attendance_log.append({
            "student_id": best_sid,
            "name": student.get("name"),
            "time": ts
        })
        save_json(ATTENDANCE_FILE, attendance_log)
        return jsonify({
            "status":"ok",
            "student_id": best_sid,
            "name": student.get("name"),
            "class": student.get("class"),
            "attendance_time": ts,
            "distance": best_dist
        })
    else:
        return jsonify({"status":"no_match","distance":best_dist})

# API: search
@app.route("/api/search")
def api_search():
    q = (request.args.get("q") or "").strip().lower()
    if not q:
        return jsonify([])
    out = []
    for s in students.values():
        if (q in (s.get("name") or "").lower() or
            q in (s.get("class") or "").lower() or
            q in (s.get("id") or "").lower() or
            q in (s.get("phone") or "").lower()):
            out.append(s)
    return jsonify(out)

# API: students list
@app.route("/api/students")
def api_students():
    return jsonify(list(students.values()))

# serve face images to the signed-in admin
@app.route("/faces/<path:filename>")
def faces(filename):
    return send_from_directory(FACES_DIR, filename)

if __name__ == "__main__":
    app.run()
