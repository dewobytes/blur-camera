import numpy as np
import random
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
disappear_progress = 0.0
smoke_particles = []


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

# KEPALAN KEPALA
def is_fist(hand_landmarks):
    lm = hand_landmarks

    return (
        lm[8].y > lm[6].y and
        lm[12].y > lm[10].y and
        lm[16].y > lm[14].y and
        lm[20].y > lm[18].y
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

def is_one_finger(hand_landmarks):
    lm = hand_landmarks

    index_up = lm[8].y < lm[6].y
    middle_down = lm[12].y > lm[10].y
    ring_down = lm[16].y > lm[14].y
    pinky_down = lm[20].y > lm[18].y

    return index_up and middle_down and ring_down and pinky_down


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

SEGMENT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "selfie_segmenter_landscape.tflite"
)

ImageSegmenter = mp.tasks.vision.ImageSegmenter
ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions

segmenter_options = ImageSegmenterOptions(
    base_options=BaseOptions(
        model_asset_path=SEGMENT_MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    output_category_mask=False,
    output_confidence_masks=True
)

try:
    with HandLandmarker.create_from_options(options) as landmarker, \
     ImageSegmenter.create_from_options(segmenter_options) as segmenter:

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
            segment_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            segmentation_result = segmenter.segment_for_video(
                segment_image,
                frame_timestamp
            )

            if segmentation_result.confidence_masks:
                person_mask = segmentation_result.confidence_masks[0].numpy_view()
            else:
                person_mask = np.ones(
                    (DISPLAY_HEIGHT, DISPLAY_WIDTH),
                    dtype=np.float32
                )

            person_mask = cv2.resize(
                person_mask,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

            person_mask = np.clip(
                person_mask,
                0.0,
                1.0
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

                    elif is_one_finger(hand_lm):
                        detected_gesture = "OFF"
                        break

                    elif is_fist(hand_lm):
                        detected_gesture = "DISAPPEAR"
                        break

            # GESTURE LOCK
            if detected_gesture and gesture_cooldown == 0:

                if detected_gesture != last_gesture:

                    blur_mode = detected_gesture
                    last_gesture = detected_gesture
                    gesture_cooldown = 20

                    if detected_gesture == "DISAPPEAR":
                        disappear_progress = 0.0

            # 3 JARI = BLUR WAJAH
            if blur_mode == "FACE":

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40)
                )

                for (x, y, w, h) in faces:
                    face = frame[y:y+h, x:x+w]

                    frame[y:y+h, x:x+w] = cv2.GaussianBlur(
                        face, (51, 51), 30
                    )

                cv2.putText(frame, "FACE BLUR", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)


            # 2 JARI = FULL BLUR
            elif blur_mode == "FULL":

                frame = cv2.GaussianBlur(frame, (35, 35), 11)

                cv2.putText(frame, "FULL SCREEN BLUR", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)


            # NARUTO DISAPPEAR
            elif blur_mode == "DISAPPEAR":

                mask = person_mask

                disappear_progress = min(
                    disappear_progress + 0.025, 1.0
                )

                background = frame.astype(np.float32)

                mask = np.clip(mask, 0, 1)

                frame = (
                    background * (1 - mask[:, :, None])
                    + background * mask[:, :, None]
                    * (1 - disappear_progress)
                )

                frame = np.clip(frame, 0, 255).astype(np.uint8)

                if disappear_progress < 1:

                    ys, xs = np.where(mask > 0.6)

                    if len(xs) > 0:
                        for _ in range(8):

                            i = random.randint(0, len(xs) - 1)

                            smoke_particles.append([
                                int(xs[i]),
                                int(ys[i]),
                                random.randint(15, 35),
                                random.randint(100, 180),
                                random.uniform(0.5, 2.0)
                            ])

                smoke_color = np.zeros_like(frame)

                smoke_alpha = np.zeros(
                    (DISPLAY_HEIGHT, DISPLAY_WIDTH),
                    dtype=np.uint8
                )

                new_particles = []

                for x, y, radius, alpha, speed in smoke_particles:

                    cv2.circle(
                        smoke_color, (x, y), radius,
                        (210, 220, 230), -1
                    )

                    cv2.circle(
                        smoke_alpha, (x, y), radius,
                        alpha, -1
                    )

                    y -= int(speed)
                    radius += 1
                    alpha -= 3

                    if alpha > 0 and radius < 70:
                        new_particles.append([
                            x, y, radius, alpha, speed
                        ])

                smoke_particles = new_particles

                smoke_color = cv2.GaussianBlur(
                    smoke_color, (51, 51), 0
                )

                smoke_alpha = cv2.GaussianBlur(
                    smoke_alpha, (51, 51), 0
                )

                alpha_map = smoke_alpha.astype(np.float32) / 255.0
                alpha_map = alpha_map[:, :, None] * 0.65

                frame = (
                    frame.astype(np.float32) * (1 - alpha_map)
                    + smoke_color.astype(np.float32) * alpha_map
                )

                frame = np.clip(frame, 0, 255).astype(np.uint8)

                cv2.putText(
                    frame, "SUBSTITUTION JUTSU!",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2
                )

                if disappear_progress >= 1.0:
                    blur_mode = "OFF"
                    smoke_particles.clear()


            # NORMAL MODE
            else:

                cv2.putText(
                    frame, "NORMAL MODE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2
                )


            # DEBUG GESTURE
            cv2.putText(
                frame,
                "Gesture: " + str(detected_gesture),
                (20, DISPLAY_HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            # TAMPILKAN KAMERA
            cv2.imshow(WINDOW_NAME, frame)

            # KELUAR
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam berhasil ditutup.")
