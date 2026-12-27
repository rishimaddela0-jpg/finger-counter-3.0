
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
print("Camera backend:", cap.getBackendName())

def count_fingers(hand_landmarks, hand_label):
    lm = hand_landmarks.landmark
    count = 0

    # Thumb
    if hand_label == "Right":
        if lm[4].x < lm[3].x:
            count += 1
    else:
        if lm[4].x > lm[3].x:
            count += 1

    # Four fingers
    tips = [8, 12, 16, 20]
    joints = [6, 10, 14, 18]

    for tip, joint in zip(tips, joints):
        if lm[tip].y < lm[joint].y:
            count += 1

    return count


while cap.isOpened():
    success, frame = cap.read()

    if not success:
        print("Cannot access webcam")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    left_count = 0
    right_count = 0

    if results.multi_hand_landmarks:
        for hand, info in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            label = info.classification[0].label
            finger_count = count_fingers(hand, label)

            if label == "Left":
                left_count = finger_count
            else:
                right_count = finger_count

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    total = left_count + right_count

    # Dashboard
    cv2.rectangle(frame, (10, 10), (500, 160), (30, 30, 30), -1)

    cv2.putText(frame, f"Left Hand: {left_count}",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 200, 0), 2)

    cv2.putText(frame, f"Right Hand: {right_count}",
                (30, 95), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 150), 2)

    cv2.putText(frame, f"TOTAL: {total}/10",
                (30, 140), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 0), 2)

    cv2.imshow("Finger Counter 2.0", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
