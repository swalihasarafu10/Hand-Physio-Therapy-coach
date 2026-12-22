import io
import os

import cv2
import numpy as np
import face_recognition
from PIL import Image

# the Faces folder is always created next to this file,
# no matter which folder you start Streamlit from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "Faces")     # registered face photos are saved here
MATCH_LIMIT = 0.5                               # smaller = stricter (library default is 0.6)
SCALE = 0.5                                     # webcam frames are shrunk to half size for speed
IMAGE_TYPES = (".jpg", ".jpeg", ".png")

os.makedirs(FACES_DIR, exist_ok=True)

# the encodings of all registered faces are kept here, so we do not
# have to read every photo again on each login
_cache = {"signature": None, "encodings": [], "ids": []}


# ---------------------------------------------------------------
#  PHOTO HELPERS (used by Register)
# ---------------------------------------------------------------
def photo_to_rgb(photo):
    """Convert the photo from st.camera_input into an RGB numpy array.
    dlib only accepts 8-bit images with 3 channels (RGB) stored in one block
    of memory, so we force exactly that."""
    image = Image.open(io.BytesIO(photo.getvalue()))
    image = image.convert("RGB")                          # always 3 channels (no alpha)
    array = np.array(image, dtype=np.uint8)               # always 8-bit numbers
    return np.ascontiguousarray(array)                    # contiguous memory layout


def get_face_encodings(image_rgb):
    """Find every face in the image. Returns a list of 128-number encodings."""
    return face_recognition.face_encodings(image_rgb)


def save_face(photo, patient_id):
    """Save the photo as Faces/<patient_id>.jpg"""
    path = os.path.join(FACES_DIR, patient_id + ".jpg")
    image = Image.open(io.BytesIO(photo.getvalue())).convert("RGB")
    image.save(path)
    return path


# ---------------------------------------------------------------
#  KNOWN FACES
# ---------------------------------------------------------------
def load_known_faces():
    """Return (encodings, patient_ids) for every photo in the Faces folder.
    The result is remembered until a photo is added or removed."""
    files = sorted(f for f in os.listdir(FACES_DIR) if f.lower().endswith(IMAGE_TYPES))
    signature = [(f, os.path.getmtime(os.path.join(FACES_DIR, f))) for f in files]

    if signature == _cache["signature"]:
        return _cache["encodings"], _cache["ids"]

    encodings = []
    ids = []
    for file_name in files:
        image = face_recognition.load_image_file(os.path.join(FACES_DIR, file_name))
        found = face_recognition.face_encodings(image)
        if len(found) == 0:
            continue                                   # no face found in this photo
        encodings.append(found[0])
        ids.append(os.path.splitext(file_name)[0])     # file name = patient id

    _cache["signature"] = signature
    _cache["encodings"] = encodings
    _cache["ids"] = ids
    return encodings, ids


def find_matching_patient(face_encoding):
    """Compare one face with all registered faces.
    Returns the patient id of the best match, or None if nobody matches."""
    known_encodings, known_ids = load_known_faces()
    if len(known_encodings) == 0:
        return None

    # distance = how different the faces are (0 = identical)
    distances = face_recognition.face_distance(known_encodings, face_encoding)
    best = int(np.argmin(distances))

    if distances[best] <= MATCH_LIMIT:
        return known_ids[best]
    return None


# ---------------------------------------------------------------
#  LIVE RECOGNITION (used by Login)
# ---------------------------------------------------------------
def identify_faces(frame_bgr):
    """Find and recognise every face in one webcam frame.
    Returns a list of (box, patient_id). The box is (top, right, bottom, left)
    in pixels of the full frame. patient_id is None for an unknown face."""
    small = cv2.resize(frame_bgr, (0, 0), fx=SCALE, fy=SCALE)       # smaller = faster
    rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

    locations = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, locations)

    results = []
    for box, encoding in zip(locations, encodings):
        top, right, bottom, left = [int(value / SCALE) for value in box]   # back to full size
        results.append(((top, right, bottom, left), find_matching_patient(encoding)))
    return results
