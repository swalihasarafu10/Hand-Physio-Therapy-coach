import os
import time

import cv2
import mediapipe as mp
import pandas as pd
import pymysql
import streamlit as st

import db
import exercises
import face_utils

st.set_page_config(page_title="Hand Physiotherapy Coach", page_icon="🖐️")

# ---------------------------------------------------------------
#  SETTINGS
# ---------------------------------------------------------------
LOGIN_TIME_LIMIT = 20     # seconds the camera looks for a registered face
CHECK_EVERY = 3           # look for faces on every 3rd frame (faster)
CONFIRM_CHECKS = 3        # the same person must be recognised this many checks in a row
NO_HAND_WAIT = 20         # give up if no hand is seen for this many seconds
FRAME_W = 640             # exercise video size
FRAME_H = 480


@st.cache_resource
def start_database():
    db.setup_database()          # runs only once, not on every click
    return True


try:
    start_database()
except pymysql.err.OperationalError as error:
    st.error("Could not connect to MySQL. Check that MySQL is running and that "
             "the password in db.py is correct.")
    st.code(str(error))
    st.stop()

# remember who is logged in (session_state survives button clicks)
if "patient" not in st.session_state:
    st.session_state.patient = None


def open_camera():
    """Open the webcam. On Windows the DirectShow backend opens faster and
    avoids common 'cannot read frame' problems."""
    if os.name == "nt":
        video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if video.isOpened():
            return video
        video.release()
    return cv2.VideoCapture(0)


# ---------------------------------------------------------------
#  REGISTER
# ---------------------------------------------------------------
def show_register():
    st.header("Register")

    name = st.text_input("Full name")
    age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)
    photo = st.camera_input("Take a clear photo of your face")

    if st.button("Register"):
        # 1. check the inputs
        if name.strip() == "":
            st.error("Please enter your name.")
            return
        if photo is None:
            st.error("Please take a photo first.")
            return

        # 2. check the face in the photo
        image = face_utils.photo_to_rgb(photo)
        encodings = face_utils.get_face_encodings(image)

        if len(encodings) == 0:
            st.error("No face found. Please retake the photo in good light.")
            return
        if len(encodings) > 1:
            st.error("More than one face found. Only you should be in the photo.")
            return

        # 3. is this face already registered?
        old_id = face_utils.find_matching_patient(encodings[0])
        if old_id is not None:
            st.warning("This face is already registered. Your Patient ID is " + old_id)
            return

        # 4. everything is fine -> register
        patient_id = db.generate_patient_id()
        face_utils.save_face(photo, patient_id)
        table_name = db.register_patient(patient_id, name.strip(), int(age))

        st.success("Registration complete!")
        st.info("Your Patient ID: " + patient_id)
        st.caption("Personal table created: " + table_name)
        st.write("Now choose **Login** from the sidebar to continue.")


# ---------------------------------------------------------------
#  LOGIN (live face recognition, like the attendance system)
# ---------------------------------------------------------------
def draw_status_bar(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(frame, text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def draw_faces(frame, faces):
    """Green box = registered patient, red box = unknown face."""
    for (top, right, bottom, left), patient_id in faces:
        if patient_id is not None:
            color, label = (0, 200, 0), "Recognised"
        else:
            color, label = (0, 0, 255), "Unknown"
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, label, (left, max(top - 10, 60)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def recognise_face_from_webcam():
    """Watch the webcam until a registered face is recognised.
    Returns the patient id, or None (time ran out / camera problem)."""
    encodings, ids = face_utils.load_known_faces()
    if len(ids) == 0:
        st.warning("No registered faces yet. Please register first.")
        return None

    video = open_camera()
    if not video.isOpened():
        st.error("Could not open the webcam. Close other apps or browser tabs that use it.")
        return None

    picture = st.empty()            # the place where video frames are shown
    found_id = None
    camera_failed = False
    faces = []                      # faces found in the latest check
    streak_id = None                # who was recognised in the last check(s)
    streak = 0                      # how many checks in a row it was the same person
    frame_number = 0
    start_time = time.time()
    message = "Looking for your face..."

    try:
        while time.time() - start_time < LOGIN_TIME_LIMIT:
            ret, frame = video.read()
            if not ret:
                st.error("Could not read the webcam. Close other apps that use the camera.")
                camera_failed = True
                break

            frame = cv2.flip(frame, 1)                    # mirror view
            frame_number += 1

            if frame_number % CHECK_EVERY == 0:
                faces = face_utils.identify_faces(frame)

                if len(faces) > 1:
                    message = "Only one person should be in front of the camera"
                    streak_id, streak = None, 0
                elif len(faces) == 1 and faces[0][1] is not None:
                    who = faces[0][1]
                    streak = streak + 1 if who == streak_id else 1
                    streak_id = who
                    message = "Recognising... hold still"
                else:
                    message = "Looking for your face..."
                    streak_id, streak = None, 0

                if streak >= CONFIRM_CHECKS:
                    found_id = streak_id

            seconds_left = int(LOGIN_TIME_LIMIT - (time.time() - start_time))
            draw_faces(frame, faces)
            draw_status_bar(frame, "%s   (%ds)" % (message, seconds_left))
            picture.image(frame, channels="BGR")

            if found_id is not None:
                break
    finally:
        video.release()             # always free the camera, even when Cancel is pressed

    picture.empty()
    if found_id is None and not camera_failed:
        st.error("Face not recognised in time. Try again in better light, "
                 "or register first.")
    return found_id


def show_login():
    st.header("Login")
    st.write("Click **Start face login** and look at the camera. "
             "You are logged in automatically when your face is recognised.")

    col1, col2 = st.columns(2)
    start = col1.button("📷 Start face login")
    col2.button("■ Cancel")          # clicking any button reloads the app, which stops the camera

    if start:
        patient_id = recognise_face_from_webcam()
        if patient_id is None:
            return

        patient = db.get_patient(patient_id)
        if patient is None:
            st.error("Your face is in the Faces folder but not in the database. "
                     "Delete the Faces folder and register again.")
            return

        st.session_state.patient = patient      # verified -> remember the patient
        st.rerun()


# ---------------------------------------------------------------
#  LIVE EXERCISE (webcam + hand tracking)
# ---------------------------------------------------------------
def draw_panel(frame, exercise, target_reps, seconds_left):
    """Black bar at the top with the exercise name, reps, time left and instructions."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(frame, (0, 0), (FRAME_W, 95), (0, 0, 0), -1)
    title = "%s   %d / %d reps" % (exercise.name, exercise.reps, target_reps)
    cv2.putText(frame, title, (15, 30), font, 0.7, (0, 255, 255), 2)
    if seconds_left is None:
        timer = "Waiting for your hand"
    else:
        timer = "Time left: %ds" % seconds_left
    cv2.putText(frame, timer, (420, 30), font, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, exercise.message, (15, 62), font, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, exercise.info, (15, 88), font, 0.55, (200, 200, 200), 1)


def run_exercise(exercise, target_reps, time_limit, table_name):
    """Show the webcam, track the hand and count reps.
    Returns (duration_in_seconds, reason). reason is one of:
       'completed'    - target reps reached
       'time_up'      - time limit reached
       'no_hand'      - no hand was seen
       'camera_error' - the webcam did not work
    If the user presses Stop, the page reloads and this function never returns.
    That is why the reps are saved in session_state on every frame (see
    save_pending_session)."""
    video = open_camera()
    if not video.isOpened():
        st.error("Could not open the webcam. Close other apps or browser tabs that use it.")
        return 0.0, "camera_error"

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.6,
                           min_tracking_confidence=0.6)
    picture = st.empty()            # the place where video frames are shown
    loop_start = time.time()
    start_time = None               # the timer starts when the hand first appears
    reason = "camera_error"
    elapsed = 0.0

    try:
        while True:
            ret, frame = video.read()
            if not ret:
                st.error("Could not read the webcam. Close other apps that use the camera.")
                reason = "camera_error"
                break

            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            frame = cv2.flip(frame, 1)                    # mirror view
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if result.multi_hand_landmarks:
                landmarks = result.multi_hand_landmarks[0]
                points = exercises.get_points(landmarks, FRAME_W, FRAME_H)
                if start_time is None:
                    start_time = time.time()
                exercise.update(points)
                mp_drawing.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS)
            else:
                exercise.message = "Show your hand to the camera"
                exercise.info = ""

            if start_time is None:
                elapsed = 0.0
                seconds_left = None
            else:
                elapsed = time.time() - start_time
                seconds_left = max(0, int(time_limit - elapsed))

            # keep the progress, so a session stopped with the Stop button is not lost
            st.session_state["pending_session"] = {
                "table_name": table_name, "exercise": exercise.name,
                "target_reps": target_reps, "reps": exercise.reps,
                "duration": elapsed, "best_value": exercise.best_value,
                "notes": exercise.value_meaning,
            }

            draw_panel(frame, exercise, target_reps, seconds_left)
            picture.image(frame, channels="BGR")

            if exercise.reps >= target_reps:
                reason = "completed"
                break
            if start_time is not None and elapsed >= time_limit:
                reason = "time_up"
                break
            if start_time is None and time.time() - loop_start > NO_HAND_WAIT:
                reason = "no_hand"
                break
    finally:
        video.release()             # always free the camera, even when Stop is pressed
        hands.close()

    picture.empty()
    st.session_state.pop("pending_session", None)   # finished normally: nothing left to save
    return elapsed, reason


def save_pending_session():
    """If an exercise was stopped half-way with the Stop button, save the reps
    done so far. Returns a message to show, or None."""
    pending = st.session_state.pop("pending_session", None)
    if pending is None:
        return None

    if pending["reps"] == 0:
        return "Exercise stopped before any full rep was counted, so nothing was saved."

    completed = pending["reps"] >= pending["target_reps"]
    db.add_session(pending["table_name"], pending["exercise"], pending["target_reps"],
                   pending["reps"], completed, round(pending["duration"], 1),
                   round(pending["best_value"], 1), pending["notes"])
    return "Exercise stopped early. Saved: %d of %d reps. Every rep counts, well done!" % (
        pending["reps"], pending["target_reps"])


def show_result(patient, exercise, target_reps, duration, reason):
    """Save the finished session (completed or partial) and show the result."""
    if reason == "camera_error":
        return                                       # the error is already shown
    if exercise.reps == 0:
        if reason == "no_hand":
            st.warning("No hand was detected, so nothing was saved. "
                       "Hold your hand in front of the camera with good light.")
        else:
            st.warning("No full rep was counted, so nothing was saved. "
                       "Try again, and take your time.")
        return

    completed = exercise.reps >= target_reps
    db.add_session(patient["table_name"], exercise.name, target_reps, exercise.reps,
                   completed, round(duration, 1), round(exercise.best_value, 1),
                   exercise.value_meaning)

    if completed:
        st.success("Well done! You reached your target of %d reps." % target_reps)
    else:
        st.info("Time is up. Saved: %d of %d reps. Every rep counts, well done!" % (
            exercise.reps, target_reps))

    c1, c2, c3 = st.columns(3)
    c1.metric("Reps", "%d / %d" % (exercise.reps, target_reps))
    c2.metric("Time (sec)", round(duration, 1))
    c3.metric("Best value", round(exercise.best_value, 1))
    st.caption(exercise.value_meaning)


# ---------------------------------------------------------------
#  HISTORY AND PROGRESS
# ---------------------------------------------------------------
def show_history(patient):
    st.subheader("Your exercise history")
    sessions = db.get_sessions(patient["table_name"])
    if len(sessions) == 0:
        st.info("No sessions yet. Finish an exercise and it will appear here.")
        return

    table = pd.DataFrame(sessions)

    shown = pd.DataFrame({
        "Date": table["session_time"],
        "Exercise": table["exercise"],
        "Reps": table["reps"].astype(str) + " / " + table["target_reps"].astype(str),
        "Status": table["completed"].apply(lambda done: "Completed" if done else "Partial"),
        "Time (sec)": table["duration_sec"],
        "Best value": table["best_value"],
    })
    st.dataframe(shown)

    st.subheader("Progress")
    chosen = st.selectbox("Show progress for", sorted(table["exercise"].unique()),
                          key="history_exercise")
    what = st.radio("Show", ["Completion %", "Reps done", "Best value"],
                    horizontal=True, key="history_what")

    one = table[table["exercise"] == chosen].sort_values(["session_time", "id"]).copy()
    one["Completion %"] = (one["reps"] / one["target_reps"] * 100).round(0)
    one["Reps done"] = one["reps"]
    one["Best value"] = one["best_value"]
    st.line_chart(one.set_index("session_time")[[what]])
    st.caption("Best value: " + one.iloc[-1]["notes"])


# ---------------------------------------------------------------
#  AFTER LOGIN: EXERCISES
# ---------------------------------------------------------------
def show_dashboard():
    patient = st.session_state.patient

    # patient card + logout in the sidebar
    st.sidebar.success("Face verified")
    st.sidebar.write("**Name:** " + patient["name"])
    st.sidebar.write("**Age:** " + str(patient["age"]))
    st.sidebar.write("**Patient ID:** " + patient["patient_id"])
    if st.sidebar.button("Logout"):
        st.session_state.patient = None
        st.rerun()

    st.header("Hand exercises")
    name = st.selectbox("Choose an exercise", list(exercises.EXERCISES.keys()))
    exercise_class = exercises.EXERCISES[name]
    st.info(exercise_class.instruction)

    c1, c2 = st.columns(2)
    target_reps = c1.number_input("Target reps", min_value=1, max_value=50, value=10)
    time_limit = c2.number_input("Time limit (seconds)", min_value=10, max_value=600,
                                 value=120, step=10)
    st.caption("You do not have to finish every rep. When the time is up, or when you "
               "press Stop, the reps you completed are saved.")

    col1, col2 = st.columns(2)
    start = col1.button("▶ Start")
    col2.button("■ Stop")        # clicking any button reloads the app, which stops the camera

    if start:
        st.write("Show your hand to the camera. Press **Stop** to finish early.")
        exercise = exercise_class()
        duration, reason = run_exercise(exercise, int(target_reps), int(time_limit),
                                        patient["table_name"])
        show_result(patient, exercise, int(target_reps), duration, reason)

    show_history(patient)


# ---------------------------------------------------------------
#  MAIN
# ---------------------------------------------------------------
st.title("🖐️ Hand Physio Coach")

# if an exercise was stopped with the Stop button, save it first
message = save_pending_session()
if message is not None:
    st.info(message)

if st.session_state.patient is not None:
    show_dashboard()
else:
    choice = st.sidebar.radio("Choose an option", ["Login", "Register"])
    if choice == "Register":
        show_register()
    else:
        show_login()

