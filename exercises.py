import math
import time
import numpy as np

# ---------------------------------------------------------------
#  SETTINGS you can tune (the live numbers on screen help you pick values)
# ---------------------------------------------------------------
CLOSED_ANGLE = 110      # average finger bend below this  = fist
OPEN_ANGLE = 150        # average finger bend above this  = open hand
SPREAD_ANGLE = 30       # index and pinky pointing this far apart = fingers spread
TOGETHER_ANGLE = 15     # index and pinky closer than this = fingers together
TOUCH_RATIO = 0.25      # thumb tip closer than (this x palm size) to a fingertip = touching
CONFIRM_FRAMES = 4      # a pose must be held for this many frames to count

FINGER_NAMES = ["INDEX", "MIDDLE", "RING", "PINKY"]
TIP_IDS = [8, 12, 16, 20]       # fingertip landmarks
DIP_IDS = [7, 11, 15, 19]       # joint just below the tip
PIP_IDS = [6, 10, 14, 18]       # middle joint
MCP_IDS = [5, 9, 13, 17]        # joint where the finger meets the palm


# ---------------------------------------------------------------
#  SMALL HELPER FUNCTIONS
# ---------------------------------------------------------------
def get_points(hand_landmarks, width, height):
    """Turn MediaPipe landmarks into 21 points (x, y, z) in pixels."""
    points = []
    for lm in hand_landmarks.landmark:
        points.append([lm.x * width, lm.y * height, lm.z * width])
    return np.array(points)


def distance(points, a, b):
    """Distance between landmark a and landmark b."""
    return float(np.linalg.norm(points[a] - points[b]))


def palm_size(points):
    """Wrist to middle finger base. Used to make distances independent of
    how close the hand is to the camera."""
    return distance(points, 0, 9)


def angle_between(v1, v2):
    """Angle in degrees between two direction vectors."""
    cos_value = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    cos_value = max(-1.0, min(1.0, cos_value))
    return math.degrees(math.acos(cos_value))


def joint_angle(points, a, b, c):
    """Angle at landmark b between the lines b->a and b->c.
    A straight finger is about 180 degrees, a curled finger is much smaller."""
    return angle_between(points[a] - points[b], points[c] - points[b])


def average_bend(points):
    """Average bend angle of the four fingers (at their middle joint)."""
    total = 0
    for i in range(4):
        total += joint_angle(points, MCP_IDS[i], PIP_IDS[i], DIP_IDS[i])
    return total / 4


def finger_is_up(points, i):
    """A finger is 'up' if its tip is farther from the wrist than its middle joint."""
    return distance(points, TIP_IDS[i], 0) > distance(points, PIP_IDS[i], 0)


# ---------------------------------------------------------------
#  BASE CLASS
# ---------------------------------------------------------------
class Exercise:
    name = ""
    instruction = ""
    value_meaning = ""          # what 'best_value' means (saved in the database notes)

    def __init__(self):
        self.reps = 0
        self.best_value = 0.0
        self.message = ""       # what the patient should do now
        self.info = ""          # live numbers shown on screen

    def update(self, points):
        pass


# ---------------------------------------------------------------
#  EXERCISE 1: FIST AND OPEN
# ---------------------------------------------------------------
class FistAndOpen(Exercise):
    name = "Fist and Open"
    instruction = "Close your hand into a fist, then open it fully. That is one rep."
    value_meaning = "Tightest fist: lowest finger bend angle in degrees (smaller = tighter)"

    def __init__(self):
        super().__init__()
        self.best_value = 180.0
        self.is_closed = False

    def update(self, points):
        angle = average_bend(points)
        self.best_value = min(self.best_value, angle)
        self.info = "Finger bend: %d deg" % angle

        if not self.is_closed:
            self.message = "Close your fist"
            if angle < CLOSED_ANGLE:
                self.is_closed = True
        else:
            self.message = "Now open your hand fully"
            if angle > OPEN_ANGLE:          # rep is counted when the hand opens again
                self.is_closed = False
                self.reps += 1


# ---------------------------------------------------------------
#  EXERCISE 2: FINGER SPREAD
# ---------------------------------------------------------------
class FingerSpread(Exercise):
    name = "Finger Spread"
    instruction = ("Keep your fingers straight. Spread them wide apart, "
                   "then bring them together. That is one rep.")
    value_meaning = "Widest finger spread in degrees (angle between index and pinky)"

    def __init__(self):
        super().__init__()
        self.best_value = 0.0
        self.is_spread = False

    def update(self, points):
        # direction of the index finger and direction of the pinky
        index_direction = points[8] - points[5]
        pinky_direction = points[20] - points[17]
        angle = angle_between(index_direction, pinky_direction)
        self.best_value = max(self.best_value, angle)
        self.info = "Spread: %d deg" % angle

        if not self.is_spread:
            self.message = "Spread your fingers wide"
            if angle > SPREAD_ANGLE:
                self.is_spread = True
        else:
            self.message = "Now bring your fingers together"
            if angle < TOGETHER_ANGLE:
                self.is_spread = False
                self.reps += 1


# ---------------------------------------------------------------
#  BASE CLASS FOR EXERCISES WITH 4 STEPS (index -> middle -> ring -> pinky)
# ---------------------------------------------------------------
class SequenceExercise(Exercise):
    value_meaning = "Fastest full round in seconds (smaller = faster)"

    def __init__(self):
        super().__init__()
        self.best_value = 999.0
        self.step = 0                   # which finger we are on (0 to 3)
        self.hold = 0                   # how many frames the pose has been held
        self.round_start = None

    def prompt(self):
        return ""

    def step_done(self, points):
        return False

    def update(self, points):
        if self.round_start is None:
            self.round_start = time.time()

        self.message = self.prompt()

        if self.step_done(points):
            self.hold += 1
        else:
            self.hold = 0

        if self.hold >= CONFIRM_FRAMES:     # pose held long enough -> next finger
            self.hold = 0
            self.step += 1
            if self.step == 4:              # all four fingers done = 1 rep
                self.step = 0
                self.reps += 1
                round_time = time.time() - self.round_start
                self.best_value = min(self.best_value, round_time)
                self.round_start = time.time()


# ---------------------------------------------------------------
#  EXERCISE 3: THUMB TO FINGERTIPS
# ---------------------------------------------------------------
class ThumbTouch(SequenceExercise):
    name = "Thumb to Fingertips"
    instruction = ("Touch your thumb to each fingertip in order: index, middle, ring, "
                   "pinky. One full round is one rep.")

    def prompt(self):
        return "Touch your thumb to your " + FINGER_NAMES[self.step]

    def step_done(self, points):
        ratio = distance(points, 4, TIP_IDS[self.step]) / palm_size(points)
        self.info = "Thumb to %s: %.2f  (touching below %.2f)" % (
            FINGER_NAMES[self.step], ratio, TOUCH_RATIO)
        return ratio < TOUCH_RATIO


# ---------------------------------------------------------------
#  EXERCISE 4: FINGER LIFT
# ---------------------------------------------------------------
class FingerLift(SequenceExercise):
    name = "Finger Lift"
    instruction = ("Start with a loose fist. Lift ONE finger at a time in order: index, "
                   "middle, ring, pinky, keeping the others curled. One full round is one rep.")

    def prompt(self):
        return "Lift only your " + FINGER_NAMES[self.step] + " finger"

    def step_done(self, points):
        up = []
        for i in range(4):
            up.append(finger_is_up(points, i))

        names_up = [FINGER_NAMES[i] for i in range(4) if up[i]]
        self.info = "Fingers up: " + (", ".join(names_up) if names_up else "none")

        others_are_down = True
        for i in range(4):
            if i != self.step and up[i]:
                others_are_down = False
        return up[self.step] and others_are_down


# name -> class, used by the dropdown in the app
EXERCISES = {}
for exercise_class in [FistAndOpen, FingerSpread, ThumbTouch, FingerLift]:
    EXERCISES[exercise_class.name] = exercise_class
