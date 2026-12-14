
from flask import Flask, render_template, request, jsonify
import sqlite3
import cv2
import numpy as np
import base64
import json
import os
from datetime import datetime
from deepface import DeepFace

app = Flask(__name__)

# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "attendance.db")

# ==========================================
# 2. FACE RECOGNITION CONFIGURATION
# ==========================================

MODEL_NAME = "Facenet512"
THRESHOLD = 0.30


# ==========================================
# 3. DATABASE CONNECTION
# ==========================================

def get_db():

    conn = sqlite3.connect(
        DATABASE,
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA busy_timeout = 30000")

    return conn


# ==========================================
# 4. CREATE DATABASE TABLES
# ==========================================

def create_tables():

    conn = get_db()

    try:

        conn.execute("PRAGMA journal_mode=WAL")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                name TEXT NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                UNIQUE(student_id, date)
            )
        """)

        conn.commit()

    finally:

        conn.close()


# ==========================================
# 5. DECODE CAMERA IMAGE
# ==========================================

def decode_image(image_data):

    if not image_data or "," not in image_data:

        raise ValueError("Invalid camera image")

    image_data = image_data.split(",", 1)[1]

    try:

        image_bytes = base64.b64decode(
            image_data,
            validate=True
        )

    except Exception:

        raise ValueError("Invalid image data")

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError("Unable to read camera image")

    return image


# ==========================================
# 6. AI FACE LIVENESS DETECTION
# ==========================================

def check_liveness(image):

    print("Starting AI Liveness Detection...", flush=True)

    faces = DeepFace.extract_faces(
        img_path=image,
        detector_backend="opencv",
        enforce_detection=True,
        align=True,
        anti_spoofing=True
    )

    if not faces:

        raise ValueError("No face detected!")

    # Only one face should be present

    if len(faces) != 1:

        raise ValueError(
            "Multiple faces detected! "
            "Please show only one face."
        )

    face = faces[0]

    # Check whether the face is real

    is_real = face.get("is_real")

    spoof_score = face.get("antispoof_score")

    print(
        "Liveness Result:",
        is_real,
        "Score:",
        spoof_score,
        flush=True
    )

    # Reject if liveness result is missing

    if is_real is None:

        raise ValueError(
            "Unable to verify face liveness."
        )

    # Reject fake faces

    if not is_real:

        raise ValueError(
            "Fake face detected! "
            "Please use your live face instead of a photograph."
        )

    print(
        "Liveness Detection PASSED!",
        flush=True
    )

    return True


# ==========================================
# 7. GENERATE FACE EMBEDDING
# ==========================================

def get_embedding(image):

    # First verify that the face is real

    check_liveness(image)

    # Generate face embedding

    result = DeepFace.represent(
        img_path=image,
        model_name=MODEL_NAME,
        detector_backend="opencv",
        enforce_detection=True
    )

    if not result:

        raise ValueError("No face detected!")

    if len(result) != 1:

        raise ValueError(
            "Please show only one face."
        )

    embedding = np.array(
        result[0]["embedding"],
        dtype=np.float32
    )

    return embedding


# ==========================================
# 8. HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# 9. STUDENT REGISTRATION PAGE
# ==========================================

@app.route("/register")
def register_page():

    return render_template("register.html")


# ==========================================
# 10. ATTENDANCE PAGE
# ==========================================

@app.route("/attendance")
def attendance_page():

    return render_template("attendance.html")


# ==========================================
# 11. REGISTER STUDENT FACE
# ==========================================

@app.route("/api/register", methods=["POST"])
def register_student():

    data = request.get_json(silent=True) or {}

    student_id = str(
        data.get("student_id", "")
    ).strip()

    name = str(
        data.get("name", "")
    ).strip()

    image_data = data.get("image", "")

    if not student_id or not name or not image_data:

        return jsonify({
            "message": "All fields are required"
        }), 400

    conn = None

    try:

        # Capture camera image

        image = decode_image(image_data)

        # Check liveness and generate embedding

        embedding = get_embedding(image)

        # Connect to database

        conn = get_db()

        # Save student details

        conn.execute(
            """
            INSERT INTO students
            (student_id, name, embedding)
            VALUES (?, ?, ?)
            """,
            (
                student_id,
                name,
                json.dumps(embedding.tolist())
            )
        )

        conn.commit()

        return jsonify({

            "message": "Student registered successfully!"

        })

    except sqlite3.IntegrityError:

        return jsonify({

            "message": "Student ID already exists"

        }), 409

    except Exception as e:

        print(
            "Registration error:",
            str(e),
            flush=True
        )

        return jsonify({

            "message": str(e)

        }), 400

    finally:

        if conn is not None:

            conn.close()


# ==========================================
# 12. COSINE DISTANCE CALCULATION
# ==========================================

def cosine_distance(embedding1, embedding2):

    norm1 = np.linalg.norm(embedding1)

    norm2 = np.linalg.norm(embedding2)

    if norm1 == 0 or norm2 == 0:

        return float("inf")

    similarity = np.dot(
        embedding1,
        embedding2
    ) / (norm1 * norm2)

    similarity = np.clip(
        similarity,
        -1.0,
        1.0
    )

    distance = 1.0 - similarity

    return float(distance)


# ==========================================
# 13. RECOGNISE FACE AND MARK ATTENDANCE
# ==========================================

@app.route("/api/recognize", methods=["POST"])
def recognize_face():

    data = request.get_json(silent=True) or {}

    image_data = data.get("image", "")

    if not image_data:

        return jsonify({

            "message": "Camera image is missing"

        }), 400

    conn = None

    try:

        # Capture current camera image

        image = decode_image(image_data)

        # Check liveness and generate face embedding

        current_embedding = get_embedding(image)

        # Connect to database

        conn = get_db()

        students = conn.execute(
            "SELECT * FROM students"
        ).fetchall()

        if not students:

            return jsonify({

                "message": "No students registered yet"

            }), 404

        best_match = None

        best_distance = float("inf")

        # Compare current face with registered faces

        for student in students:

            stored_embedding = np.array(
                json.loads(student["embedding"]),
                dtype=np.float32
            )

            distance = cosine_distance(
                current_embedding,
                stored_embedding
            )

            print(
                "Comparing:",
                student["student_id"],
                "Distance:",
                distance,
                flush=True
            )

            if distance < best_distance:

                best_distance = distance

                best_match = student

        # Check whether the face matches

        if (
            best_match is None
            or best_distance > THRESHOLD
        ):

            return jsonify({

                "message": "Face not recognised",

                "distance": round(best_distance, 4)

            }), 404

        # Get current date and time

        now = datetime.now()

        date = now.strftime("%Y-%m-%d")

        time = now.strftime("%H:%M:%S")

        # Insert attendance

        try:

            conn.execute(
                """
                INSERT INTO attendance
                (student_id, name, date, time)
                VALUES (?, ?, ?, ?)
                """,
                (
                    best_match["student_id"],
                    best_match["name"],
                    date,
                    time
                )
            )

            conn.commit()

            message = "Attendance marked successfully!"

        except sqlite3.IntegrityError:

            message = "Attendance already marked today!"

        return jsonify({

            "message": message,

            "name": best_match["name"],

            "student_id": best_match["student_id"],

            "distance": round(best_distance, 4)

        })

    except Exception as e:

        print(
            "Recognition error:",
            str(e),
            flush=True
        )

        return jsonify({

            "message": str(e)

        }), 400

    finally:

        if conn is not None:

            conn.close()


# ==========================================
# 14. DISPLAY TODAY'S ATTENDANCE
# ==========================================

@app.route("/api/attendance")
def get_attendance():

    today = datetime.now().strftime("%Y-%m-%d")

    conn = get_db()

    try:

        records = conn.execute(
            """
            SELECT student_id, name, date, time
            FROM attendance
            WHERE date = ?
            ORDER BY time DESC
            """,
            (today,)
        ).fetchall()

        return jsonify([

            dict(row) for row in records

        ])

    finally:

        conn.close()


# ==========================================
# 15. DISPLAY REGISTERED STUDENTS
# ==========================================

@app.route("/api/students")
def get_students():

    conn = get_db()

    try:

        students = conn.execute(
            """
            SELECT student_id, name
            FROM students
            ORDER BY name
            """
        ).fetchall()

        return jsonify([

            dict(row) for row in students

        ])

    finally:

        conn.close()


# ==========================================
# 16. START APPLICATION
# ==========================================

if __name__ == "__main__":

    print(
        "Creating database...",
        flush=True
    )

    create_tables()

    print(
        "Database created successfully!",
        flush=True
    )

    print(
        "Starting Face Recognition Attendance System...",
        flush=True
    )

    print(
        "AI Liveness Detection Enabled!",
        flush=True
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
