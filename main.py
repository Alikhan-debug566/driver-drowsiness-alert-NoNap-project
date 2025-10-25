import cv2
import mediapipe as mp
import math
import time
import winsound

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

calibrated_open_value = None
calibrating = True
samples = []

eyes_closed_start = None
ALERT_THRESHOLD = 3

with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:
    start_time = time.time()

    while True:
        success, img = cap.read()
        if not success:
            break

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(imgRGB)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                left_eye_top = face_landmarks.landmark[386]
                left_eye_bottom = face_landmarks.landmark[374]
                right_eye_top = face_landmarks.landmark[159]
                right_eye_bottom = face_landmarks.landmark[145]

                left_eye_distance = math.dist(
                    (left_eye_top.x, left_eye_top.y),
                    (left_eye_bottom.x, left_eye_bottom.y)
                )
                right_eye_distance = math.dist(
                    (right_eye_top.x, right_eye_top.y),
                    (right_eye_bottom.x, right_eye_bottom.y)
                )
                eye_open_value = (left_eye_distance + right_eye_distance) / 2

                if calibrating:
                    samples.append(eye_open_value)
                    cv2.putText(img, "Keep your eyes OPEN for calibration...", (30, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    if time.time() - start_time > 3:
                        calibrated_open_value = sum(samples) / len(samples)
                        calibrating = False
                else:
                    threshold = calibrated_open_value * 0.75
                    eyes_open = eye_open_value > threshold

                    eye_status = "Eyes Open" if eyes_open else "Eyes Closed"

                    if not eyes_open:
                        if eyes_closed_start is None:
                            eyes_closed_start = time.time()
                        elif time.time() - eyes_closed_start > ALERT_THRESHOLD:
                            winsound.Beep(2000, 1000)
                            eyes_closed_start = None
                    else:
                        eyes_closed_start = None

                    mp_drawing.draw_landmarks(
                        img, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1),
                        mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1)
                    )

                    cv2.putText(img, f"{eye_status}", (30, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                                (0, 255, 0) if eyes_open else (0, 0, 255), 3)
                    cv2.putText(img, f"Value: {eye_open_value:.3f}", (30, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(img, f"Threshold: {threshold:.3f}", (30, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Eye Detection (Calibrated)", img)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
