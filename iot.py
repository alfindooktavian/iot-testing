import cv2
import os
import numpy as np
import time
import requests
import threading
import onnxruntime as ort
from picamera2 import Picamera2

# ======================
# CONFIG
# ======================
FACE_DIR = "mentor_faces"
MODEL_PATH = "models/arcface.onnx"

API_BASE = "http://192.168.1.xxx:8000/api"  # 🔥 GANTI IP
IOT_KEY = "super-secret-key-raspberry"

THRESHOLD = 0.5
INTERVAL = 1.2
DETECT_EVERY = 5
FACE_SIZE = (112, 112)

ATTENDANCE_COOLDOWN = 5
POST_ATTEND_DELAY = 6

SYNC_INTERVAL = 60

# ======================
# INIT
# ======================
if not os.path.exists(FACE_DIR):
    os.makedirs(FACE_DIR)

session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# 🔥 CAMERA PI MODULE 3
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"size": (320, 240)}  # 🔥 ringan
))
picam2.start()

blink_state = {}

ui_message = ""
ui_color = (0, 255, 0)
ui_time = 0
UI_DURATION = 3

last_sync_time = None
last_sync = 0

mentor_map = {}

# ======================
# EMBEDDING
# ======================
def get_embedding(face_img):
    face = cv2.resize(face_img, FACE_SIZE)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype(np.float32) / 255.0
    face = np.transpose(face, (2, 0, 1))
    face = np.expand_dims(face, axis=0)

    emb = session.run(None, {input_name: face})[0][0]
    return emb / np.linalg.norm(emb)

# ======================
# UTIL
# ======================
def cosine(a, b):
    return 1 - np.dot(a, b)

# ======================
# SYNC
# ======================
def sync_mentors():
    global last_sync_time, mentor_map

    headers = {"x-api-key": IOT_KEY}
    url = f"{API_BASE}/mentors/iot"

    if last_sync_time:
        url += f"?last_sync={last_sync_time}"

    try:
        res = requests.get(url, headers=headers, timeout=5)

        if res.status_code != 200:
            print("[SYNC ERROR]", res.status_code)
            return

        data = res.json()
        last_sync_time = data.get("server_time")

        for mentor in data.get("data", []):
            mentor_id = mentor["id"]
            image_url = mentor["face_image_url"]

            mentor_map[mentor_id] = mentor.get("name", f"ID {mentor_id}")
            file_path = f"{FACE_DIR}/{mentor_id}.jpg"

            img_res = requests.get(image_url, timeout=5)
            if img_res.status_code == 200:
                with open(file_path, "wb") as f:
                    f.write(img_res.content)

                print(f"[SYNC] Mentor {mentor_id} updated")

    except Exception as e:
        print("[SYNC ERROR]", e)

# ======================
# LOAD DB
# ======================
def load_database():
    db = []
    for file in os.listdir(FACE_DIR):
        if file.endswith((".jpg", ".png")):
            try:
                mentor_id = int(os.path.splitext(file)[0])
            except:
                continue

            img = cv2.imread(os.path.join(FACE_DIR, file))
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) == 0:
                continue

            x, y, w, h = faces[0]
            crop = img[y:y+h, x:x+w]

            emb = get_embedding(crop)
            db.append((mentor_id, emb))

    print("[DB] Loaded:", len(db))
    return db

# ======================
# SEND ATTENDANCE
# ======================
def send_attendance(mentor_id):
    global ui_message, ui_color, ui_time

    headers = {"x-api-key": IOT_KEY}
    payload = {"mentor_id": mentor_id}

    try:
        res = requests.post(
            f"{API_BASE}/mentor-attendance/iot",
            json=payload,
            headers=headers,
            timeout=3
        )

        data = res.json()
        message = data.get("message", "")

        if res.status_code in [200, 201]:
            ui_message = f"✓ {message}"
            ui_color = (0, 200, 0)
        else:
            ui_message = f"✗ {message}"
            ui_color = (0, 0, 255)

        blink_state[mentor_id]["last_attend"] = time.time()
        blink_state[mentor_id]["locked"] = True
        ui_time = time.time()

    except:
        ui_message = "✗ Backend error"
        ui_color = (0, 0, 255)
        ui_time = time.time()


def send_attendance_async(mentor_id):
    threading.Thread(target=send_attendance, args=(mentor_id,), daemon=True).start()

# ======================
# START
# ======================
sync_mentors()
db = load_database()

last_recog_time = 0
faces = []
frame_count = 0

# ======================
# MAIN LOOP
# ======================
while True:
    frame = picam2.capture_array()

    # AUTO SYNC
    if time.time() - last_sync > SYNC_INTERVAL:
        sync_mentors()
        db = load_database()
        last_sync = time.time()

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if frame_count % DETECT_EVERY == 0:
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    now = time.time()
    results = []

    for (x, y, w, h) in faces:
        crop = frame[y:y+h, x:x+w]
        label = "Please Blink"

        if now - last_recog_time > INTERVAL:
            emb = get_embedding(crop)

            min_dist = 999
            identity = None

            for mentor_id, db_emb in db:
                dist = cosine(emb, db_emb)
                if dist < min_dist:
                    min_dist = dist
                    identity = mentor_id

            if min_dist < THRESHOLD and identity is not None:
                if identity not in blink_state:
                    blink_state[identity] = {
                        "closed": False,
                        "last_attend": 0,
                        "locked": False
                    }

                name = mentor_map.get(identity, f"ID {identity}")
                time_since = now - blink_state[identity]["last_attend"]

                if blink_state[identity]["locked"]:
                    if time_since < POST_ATTEND_DELAY:
                        label = name
                        results.append(label)
                        continue
                    else:
                        blink_state[identity]["locked"] = False

                gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                eyes = eye_cascade.detectMultiScale(gray_crop, 1.1, 5)

                if len(eyes) == 1:
                    blink_state[identity]["closed"] = True
                    label = "Blinking..."
                else:
                    if blink_state[identity]["closed"]:
                        if time_since > ATTENDANCE_COOLDOWN:
                            send_attendance_async(identity)

                        blink_state[identity]["closed"] = False
                        label = name
                    else:
                        label = "Please Blink"
            else:
                label = "No Match"

            last_recog_time = now

        results.append(label)

    # DRAW
    for i, (x, y, w, h) in enumerate(faces):
        name = results[i] if i < len(results) else "Detecting..."
        color = (0, 255, 0) if name not in ["No Match", "Please Blink", "Blinking..."] else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, name, (x, y-10 if y-10 > 10 else y+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # UI MESSAGE
    if ui_message and (time.time() - ui_time < UI_DURATION):
        cv2.putText(frame, ui_message, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ui_color, 2)

    cv2.imshow("Face IoT", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()