
import cv2
import mediapipe as mp
import os

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "hand_landmarker.task"
)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

latest_result = None

blur_mode = "OFF"
last_gesture = None
gesture_cooldown = 0


def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result


options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    result_callback=result_callback
)


# DETEKSI 2 JARI
def is_peace_sign(hand_landmarks):
    lm = hand_landmarks

    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_down = lm[16].y > lm[14].y
    pinky_down = lm[20].y > lm[18].y

    return index_up and middle_up and ring_down and pinky_down


# DETEKSI 3 JARI
def is_three_fingers(hand_landmarks):
    lm = hand_landmarks

    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_down = lm[20].y > lm[18].y

    return index_up and middle_up and ring_up and pinky_down


# PENGATURAN KAMERA
DISPLAY_WIDTH = 520
DISPLAY_HEIGHT = 405

CAMERA_INDEX = 0  # Ganti sesuai index webcam USB kamu

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Kamera tidak ditemukan!")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Kamera berhasil dibuka!")
print("Tekan Q untuk keluar.")

WINDOW_NAME = "Camera Blur - Gesture Lock"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

frame_timestamp = 0

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Gagal membaca kamera!")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(
                frame,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

            # PROSES MEDIAPIPE
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            frame_timestamp += 33

            landmarker.detect_async(
                mp_image,
                frame_timestamp
            )

            # DETEKSI GESTURE
            detected_gesture = None

            if latest_result and latest_result.hand_landmarks:

                for hand_lm in latest_result.hand_landmarks:

                    if is_three_fingers(hand_lm):
                        detected_gesture = "FACE"
                        break

                    elif is_peace_sign(hand_lm):
                        detected_gesture = "FULL"
                        break

            # GESTURE LOCK
            if detected_gesture and gesture_cooldown == 0:

                if detected_gesture != last_gesture:
                    blur_mode = detected_gesture
                    last_gesture = detected_gesture
                    gesture_cooldown = 20

            if gesture_cooldown > 0:
                gesture_cooldown -= 1

            if detected_gesture is None:
                last_gesture = None

            # 3 JARI = BLUR WAJAH
            if blur_mode == "FACE":

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40)
                )

                for (x, y, w, h) in faces:

                    face = frame[y:y+h, x:x+w]

                    blurred_face = cv2.GaussianBlur(
                        face,
                        (51, 51),
                        30
                    )

                    frame[y:y+h, x:x+w] = blurred_face

                cv2.putText(
                    frame,
                    "FACE BLUR - LOCKED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # 2 JARI = FULL SCREEN BLUR
            elif blur_mode == "FULL":

                frame = cv2.GaussianBlur(
                    frame,
                    (35, 35),
                    11
                )

                cv2.putText(
                    frame,
                    "FULL SCREEN BLUR - LOCKED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # NORMAL MODE
            else:

                cv2.putText(
                    frame,
                    "NORMAL MODE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            # TAMPILKAN MODE
            cv2.imshow(WINDOW_NAME, frame)

            # KELUAR DENGAN Q
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam berhasil ditutup.")
