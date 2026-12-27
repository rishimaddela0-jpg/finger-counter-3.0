
import customtkinter as ctk
import cv2
import mediapipe as mp
from PIL import Image, ImageTk


# -------------------------------
# 1. Dashboard appearance
# -------------------------------

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Finger Counter 3.0")
app.geometry("1100x850")

camera = None
camera_running = False
hands = None
video_photo = None


# -------------------------------
# 2. MediaPipe setup
# -------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# -------------------------------
# 3. Dashboard heading
# -------------------------------

title = ctk.CTkLabel(
    app,
    text="FINGER COUNTER 3.0",
    font=("Arial", 32, "bold")
)
title.pack(pady=20)

subtitle = ctk.CTkLabel(
    app,
    text="REAL-TIME HAND TRACKING SYSTEM",
    font=("Arial", 16)
)
subtitle.pack(pady=5)


# -------------------------------
# 4. Camera display
# -------------------------------

video_label = ctk.CTkLabel(
    app,
    text="CAMERA NOT STARTED",
    font=("Arial", 20)
)
video_label.pack(pady=15)


# -------------------------------
# 5. Finger count display
# -------------------------------

counts_frame = ctk.CTkFrame(app)
counts_frame.pack(
    fill="x",
    padx=30,
    pady=15
)

left_label = ctk.CTkLabel(
    counts_frame,
    text="LEFT HAND: 0",
    font=("Arial", 22, "bold")
)
left_label.pack(side="left", expand=True, pady=25)

right_label = ctk.CTkLabel(
    counts_frame,
    text="RIGHT HAND: 0",
    font=("Arial", 22, "bold")
)
right_label.pack(side="left", expand=True, pady=25)

total_label = ctk.CTkLabel(
    app,
    text="TOTAL FINGERS: 0 / 10",
    font=("Arial", 30, "bold")
)
total_label.pack(pady=15)

status_label = ctk.CTkLabel(
    app,
    text="Status: Camera stopped",
    font=("Arial", 14)
)
status_label.pack(pady=5)


# -------------------------------
# 6. Finger counting function
# -------------------------------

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


# -------------------------------
# 7. Update camera
# -------------------------------

def update_camera():

    global video_photo

    if not camera_running or camera is None:
        return

    success, frame = camera.read()

    if success:

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        left_count = 0
        right_count = 0

        if results.multi_hand_landmarks:

            for hand, info in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):

                label = info.classification[0].label

                finger_count = count_fingers(
                    hand,
                    label
                )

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

        # Update counters
        left_label.configure(
            text=f"LEFT HAND: {left_count}"
        )

        right_label.configure(
            text=f"RIGHT HAND: {right_count}"
        )

        total_label.configure(
            text=f"TOTAL FINGERS: {total} / 10"
        )

        # Display video
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)
        image.thumbnail((900, 480))

        video_photo = ImageTk.PhotoImage(image)

        video_label.configure(
            image=video_photo,
            text=""
        )

    else:
        status_label.configure(
            text="Status: Unable to read camera frame"
        )

    if camera_running:
        app.after(30, update_camera)


# -------------------------------
# 8. Start camera
# -------------------------------

def start_camera():

    global camera, camera_running

    print("START CAMERA BUTTON CLICKED")

    if camera_running:
        return

    camera = cv2.VideoCapture(
        0,
        cv2.CAP_AVFOUNDATION
    )

    if not camera.isOpened():

        camera.release()
        camera = None

        status_label.configure(
            text="Status: Cannot open camera"
        )

        return

    camera_running = True

    status_label.configure(
        text="Status: Camera running"
    )

    start_button.configure(
        state="disabled"
    )

    stop_button.configure(
        state="normal"
    )

    update_camera()


# -------------------------------
# 9. Stop camera
# -------------------------------

def stop_camera():

    global camera, camera_running, video_photo

    camera_running = False

    if camera is not None:
        camera.release()
        camera = None

    video_photo = None

    video_label.configure(
        image=None,
        text="CAMERA STOPPED"
    )

    left_label.configure(text="LEFT HAND: 0")
    right_label.configure(text="RIGHT HAND: 0")
    total_label.configure(text="TOTAL FINGERS: 0 / 10")

    status_label.configure(
        text="Status: Camera stopped"
    )

    start_button.configure(state="normal")
    stop_button.configure(state="disabled")


# -------------------------------
# 10. Buttons
# -------------------------------

buttons_frame = ctk.CTkFrame(app)
buttons_frame.pack(pady=20)

start_button = ctk.CTkButton(
    buttons_frame,
    text="START CAMERA",
    command=start_camera,
    width=200,
    height=50
)
start_button.pack(side="left", padx=15, pady=15)

stop_button = ctk.CTkButton(
    buttons_frame,
    text="STOP CAMERA",
    command=stop_camera,
    width=200,
    height=50,
    state="disabled"
)
stop_button.pack(side="left", padx=15, pady=15)


# -------------------------------
# 11. Close application
# -------------------------------

def close_app():

    global camera_running, camera

    camera_running = False

    if camera is not None:
        camera.release()
        camera = None

    if hands is not None:
        hands.close()

    app.destroy()


app.protocol(
    "WM_DELETE_WINDOW",
    close_app
)


# -------------------------------
# 12. Run dashboard
# -------------------------------

app.mainloop()
