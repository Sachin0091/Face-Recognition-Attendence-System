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

# API: register (expects JSON)
@app.route("/api/register", methods=["POST"])
def api_register():
    payload = request.get_json()
    if not payload:
        return jsonify({"status":"error","msg":"No JSON payload"}), 400

    # fields
    name = (payload.get("name") or "").strip()
    student_id = (payload.get("student_id") or "").strip()
    clazz = (payload.get("class") or "").strip()
    phone = (payload.get("phone") or "").strip()
    address = (payload.get("address") or "").strip()
    image_data = payload.get("image")

    # basic validation (mirror client)
    if not name or not student_id or not image_data:
        return jsonify({"status":"error","msg":"name, student_id and image required"}), 400

    if len(name) > 40 or len(student_id) > 40 or len(clazz) > 40 or len(phone) > 40 or len(address) > 40:
        return jsonify({"status":"error","msg":"Fields must be <= 40 characters"}), 400

    # student_id becomes a file name, so restrict it to safe characters
    if not re.fullmatch(r"[A-Za-z0-9_-]+", student_id):
        return jsonify({"status":"error","msg":"Student ID may only contain letters, digits, - and _"}), 400

    # Registering again would replace another student's face and details.
    if student_id in students:
        return jsonify({"status":"error","msg":"Student ID is already registered"}), 409

    # name letters/spaces/'- only
    for ch in name:
        if not (ch.isalpha() or ch.isspace() or ch in ("'", "-")):
            return jsonify({"status":"error","msg":"Name contains invalid characters"}), 400
    # phone digits only
    if phone and not phone.isdigit():
        return jsonify({"status":"error","msg":"Phone must contain digits only"}), 400

    # decode image and save
    try:
        pil = decode_data_url_to_pil(image_data)
    except Exception as e:
        return jsonify({"status":"error","msg":"Invalid image data"}), 400

    img_path = os.path.join(FACES_DIR, f"{student_id}.jpg")
    pil.save(img_path, format="JPEG", quality=85)

    # compute encoding
    try:
        img_arr = np.array(pil)
        encs = face_recognition.face_encodings(img_arr)
        if len(encs) == 0:
            os.remove(img_path)
            return jsonify({"status":"error","msg":"No face detected in image"}), 400
        enc = encs[0].tolist()
    except Exception as e:
        if os.path.exists(img_path):
            os.remove(img_path)
        return jsonify({"status":"error","msg":"Face processing failed"}), 500

    # store
    encodings[student_id] = enc
    students[student_id] = {
        "id": student_id,
        "name": name,
        "class": clazz,
        "phone": phone,
        "address": address,
        "img": f"faces/{student_id}.jpg",
        "registered_at": datetime.utcnow().isoformat()
    }

    save_json(ENCODINGS_FILE, encodings)
    save_json(STUDENTS_FILE, students)

    return jsonify({"status":"ok","registered_at":students[student_id]["registered_at"]})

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
