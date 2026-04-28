import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math

pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.75,
                       min_tracking_confidence=0.75)
draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

prev_x, prev_y = 0, 0
smooth = 7
last_action = time.time()
ACTION_DELAY = 0.7

def fingers_up(hand):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    fingers.append(hand.landmark[4].x < hand.landmark[3].x)  # Thumb
    for tip in tips[1:]:
        fingers.append(hand.landmark[tip].y < hand.landmark[tip - 2].y)

    return fingers

def can_act():
    global last_action
    if time.time() - last_action > ACTION_DELAY:
        last_action = time.time()
        return True
    return False

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        fingers = fingers_up(hand)

        ix, iy = int(hand.landmark[8].x * w), int(hand.landmark[8].y * h)
        sx = np.interp(ix, (0, w), (0, screen_w))
        sy = np.interp(iy, (0, h), (0, screen_h))

        cx = prev_x + (sx - prev_x) / smooth
        cy = prev_y + (sy - prev_y) / smooth

        # 🟢 MOVE
        if fingers == [False, True, False, False, False]:
            pyautogui.moveTo(cx, cy)
            prev_x, prev_y = cx, cy
            cv2.putText(frame, "MOVE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)

        # 🟡 LEFT CLICK
        elif fingers == [False, True, True, False, False] and can_act():
            pyautogui.click()
            cv2.putText(frame, "LEFT CLICK", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 3)

        # 🔵 RIGHT CLICK
        elif fingers == [False, True, True, True, False] and can_act():
            pyautogui.rightClick()
            cv2.putText(frame, "RIGHT CLICK", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

        # 🔻 MINIMIZE
        elif fingers == [False, False, False, False, False] and can_act():
            pyautogui.hotkey("win", "down")
            cv2.putText(frame, "MINIMIZE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 3)

        # ❌ CLOSE
        elif fingers == [False, True, True, True, True] and can_act():
            pyautogui.hotkey("alt", "f4")
            cv2.putText(frame, "CLOSE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 3)

        # 🔙 BACK
        elif fingers == [True, False, False, False, False] and can_act():
            pyautogui.hotkey("alt", "left")
            cv2.putText(frame, "BACK", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (200,200,200), 3)

        # 🔜 FORWARD
        elif fingers == [True, False, False, False, True] and can_act():
            pyautogui.hotkey("alt", "right")
            cv2.putText(frame, "FORWARD", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (200,200,0), 3)

        # 🔃 SCROLL
        x1, y1 = int(hand.landmark[4].x * w), int(hand.landmark[4].y * h)
        x2, y2 = int(hand.landmark[8].x * w), int(hand.landmark[8].y * h)
        dist = math.hypot(x2 - x1, y2 - y1)

        if dist < 35:
            pyautogui.scroll(-50)
            cv2.putText(frame, "SCROLL DOWN", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
        elif dist > 140:
            pyautogui.scroll(50)
            cv2.putText(frame, "SCROLL UP", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)

    cv2.imshow("Advanced Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()