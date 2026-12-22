# Hand Physio Coach (Streamlit)

Face-recognition login + hand exercises with rep counting, saved to MySQL.

Tested with **Python 3.11.9**. Windows 64-bit commands are shown below.

## 1. Create a clean virtual environment

Delete any old `.venv` first. Leftovers (an old `dlib`, NumPy 2.x, ...) cause the
"Unsupported image type" error.

```
deactivate
rmdir /s /q .venv
py -3.11 -m venv .venv
.venv\Scripts\activate
python --version
python -m pip install --upgrade pip
```

`python --version` must show 3.11.x.

## 2. Install the libraries

```
pip install -r requirements.txt
pip install face_recognition==1.3.0 --no-deps
```

`requirements.txt` pins every package (including the ones other packages install
automatically), so you get exactly the versions that were tested together.

Why two steps? The `face_recognition` package asks for a plain `dlib`, which has to be
compiled with C++ tools. We use `dlib-bin` (prebuilt, listed in requirements.txt)
and install `face_recognition` with `--no-deps` so pip does not try to add `dlib`.

### Versions used

| Library | Version | Why |
|---|---|---|
| numpy | 1.26.4 | works with OpenCV 4.11 and MediaPipe 0.10.21 |
| opencv-contrib-python | 4.11.0.86 | OpenCV; MediaPipe needs this one, so do not also install plain `opencv-python` |
| mediapipe | 0.10.21 | has the `mp.solutions.hands` API used in the code |
| streamlit | 1.45.1 | web app |
| pandas | 2.2.3 | history table and chart |
| pyarrow | 17.0.0 | used by Streamlit tables; newer versions need NumPy 2.x and crash the history table |
| PyMySQL | 1.1.1 | MySQL connection |
| cryptography | 43.0.3 | PyMySQL needs it for MySQL 8 passwords |
| Pillow | 10.4.0 | image handling |
| dlib-bin | 20.0.1.post1 | prebuilt dlib (no compiler needed) |
| face_recognition | 1.3.0 | face recognition (installed with --no-deps) |
| face_recognition_models | 0.3.0 | face models |
| setuptools | 75.8.0 | face_recognition_models needs `pkg_resources` |
| Click | 8.1.8 | needed by face_recognition |

## 3. MySQL

1. Install and start MySQL Server.
2. Open `db.py` and set your password in `DB_CONFIG`.
3. The database `physio_db` and its tables are created automatically.


## 4. Run

```
streamlit run app.py
```

Registered face photos are saved in the `Faces` folder.

## How it works

* **Register**: take a photo in the browser, enter your name and age, and get a
  12-digit Patient ID. A personal table is created for you in MySQL.
* **Login**: click *Start face login*. The webcam runs live and you are logged in
  automatically as soon as a registered face is recognised (the app gives up after
  20 seconds). Only one person should be in front of the camera.
* **Exercises**: choose an exercise, a target number of reps and a time limit.
  - Reach the target: the session is saved as **Completed**.
  - Time runs out, or you press **Stop**: the reps you finished are saved as **Partial**.
  - No full rep counted: nothing is saved.
* **History**: every session is listed as "reps done / target". The chart can show
  completion %, reps done or the best value.

Limitation: face login has no "liveness" check, so a photo of a registered patient
held up to the camera could be accepted. A blink check can be added later.

## Troubleshooting

* **Face error "Unsupported image type"**: you still have an old dlib or NumPy 2.x.
  Recreate the venv (step 1).
* **Camera busy / cannot read frame**: close other apps and browser tabs using the webcam.
* **Exercise not counting**: tune the numbers at the top of `exercises.py`
  (the live values are shown on the video).
* **Face login does not recognise you**: use good light, face the camera, and take off a hat or sunglasses. If it still fails, raise `MATCH_LIMIT` from 0.5 to 0.55 in `face_utils.py`.
* **"Camera busy" right after Register**: the browser camera needs a few seconds to release the webcam. Wait a moment and click Start again.