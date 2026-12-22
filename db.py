import os
import random
import re
import pymysql

# ---------- CHANGE THESE TO MATCH YOUR MYSQL ----------
DB_CONFIG = {
    "host": "localhost",
    "user": "Your username",
    "password": os.environ.get("PHYSIO_DB_PASSWORD", "Your Password"),
    "charset": "utf8mb4",        # so names in any language (e.g. Malayalam) are saved correctly
}
DB_NAME = "physio_db"


def get_connection():
    """Open a connection to our database."""
    return pymysql.connect(
        **DB_CONFIG,
        database=DB_NAME,
        cursorclass=pymysql.cursors.DictCursor,   # rows come back as dictionaries
    )


def setup_database():
    """Create the database and the main 'patients' table (only if missing)."""
    conn = pymysql.connect(**DB_CONFIG)
    cursor = conn.cursor()
    cursor.execute("CREATE DATABASE IF NOT EXISTS " + DB_NAME + " CHARACTER SET utf8mb4")
    conn.close()

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id    CHAR(12) PRIMARY KEY,
            name          VARCHAR(100) NOT NULL,
            age           INT NOT NULL,
            face_file     VARCHAR(255) NOT NULL,
            table_name    VARCHAR(150) NOT NULL,
            registered_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def generate_patient_id():
    """Random 12 digit number that is not used by anyone else."""
    conn = get_connection()
    cursor = conn.cursor()
    while True:
        patient_id = str(random.randint(10 ** 11, 10 ** 12 - 1))   # always 12 digits
        cursor.execute("SELECT patient_id FROM patients WHERE patient_id = %s", (patient_id,))
        if cursor.fetchone() is None:
            break
    conn.close()
    return patient_id


def make_table_name(name, patient_id):
    """Turn a patient's name into a safe MySQL table name.
    Example: 'John Doe' -> 'patient_john_doe'
    Table names cannot be passed as %s values, so we keep only letters,
    numbers and underscores. This also blocks SQL injection."""
    clean = re.sub(r"[^a-z0-9]", "_", name.strip().lower())[:40]
    table_name = clean

    # if another patient already has the same name, add the last 4 digits of the id
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT patient_id FROM patients WHERE table_name = %s", (table_name,))
    if cursor.fetchone() is not None:
        table_name = table_name + "_" + patient_id[-4:]
    conn.close()
    return table_name


def register_patient(patient_id, name, age):
    """Save the patient and create their personal table."""
    face_file = patient_id + ".jpg"
    table_name = make_table_name(name, patient_id)

    conn = get_connection()
    cursor = conn.cursor()

    # 1. save the patient details
    cursor.execute(
        "INSERT INTO patients (patient_id, name, age, face_file, table_name) "
        "VALUES (%s, %s, %s, %s, %s)",
        (patient_id, name, age, face_file, table_name),
    )

    # 2. create a table just for this patient (for their exercise sessions)
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS `" + table_name + "` ("
        "id INT AUTO_INCREMENT PRIMARY KEY, "
        "session_time DATETIME DEFAULT CURRENT_TIMESTAMP, "
        "exercise VARCHAR(100), "
        "target_reps INT, "
        "reps INT, "
        "completed BOOLEAN, "
        "duration_sec FLOAT, "
        "best_value FLOAT, "
        "notes VARCHAR(255))"
    )
    conn.commit()
    conn.close()
    return table_name


def get_patient(patient_id):
    """Return the patient's details as a dictionary (or None)."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE patient_id = %s", (patient_id,))
    patient = cursor.fetchone()
    conn.close()
    return patient


def get_sessions(table_name):
    """Return all exercise sessions saved in a patient's own table."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM `" + table_name + "` ORDER BY session_time DESC, id DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows


def add_session(table_name, exercise, target_reps, reps, completed,
                duration_sec, best_value, notes=""):
    """Save one exercise session in the patient's own table.
    completed = True if the patient reached the target reps, False for a partial session."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO `" + table_name + "` "
        "(exercise, target_reps, reps, completed, duration_sec, best_value, notes) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (exercise, target_reps, reps, completed, duration_sec, best_value, notes),
    )
    conn.commit()
    conn.close()
