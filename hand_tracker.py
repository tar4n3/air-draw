import math
import mediapipe as mp


WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.6, tracking_conf=0.6):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            model_complexity=0,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_hands = self._mp_hands

    def process(self, frame_rgb):
        return self._hands.process(frame_rgb)

    @staticmethod
    def fingertip_px(hand_landmarks, frame_w, frame_h):
        lm = hand_landmarks.landmark[INDEX_TIP]
        return int(lm.x * frame_w), int(lm.y * frame_h)

    @staticmethod
    def is_pointing(hand_landmarks):
        """index out, other fingers curled"""
        lm = hand_landmarks.landmark

        def dist(a, b):
            return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)

        index_extended = dist(INDEX_TIP, WRIST) > dist(INDEX_MCP, WRIST) * 1.4
        middle_curled = dist(MIDDLE_TIP, WRIST) < dist(MIDDLE_MCP, WRIST) * 1.4
        ring_curled = dist(RING_TIP, WRIST) < dist(RING_MCP, WRIST) * 1.4
        pinky_curled = dist(PINKY_TIP, WRIST) < dist(PINKY_MCP, WRIST) * 1.4

        return index_extended and middle_curled and ring_curled and pinky_curled

    @staticmethod
    def is_open_palm(hand_landmarks):
        """all fingers extended"""
        lm = hand_landmarks.landmark

        def dist(a, b):
            return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)

        index_extended = dist(INDEX_TIP, WRIST) > dist(INDEX_MCP, WRIST) * 1.4
        middle_extended = dist(MIDDLE_TIP, WRIST) > dist(MIDDLE_MCP, WRIST) * 1.4
        ring_extended = dist(RING_TIP, WRIST) > dist(RING_MCP, WRIST) * 1.4
        pinky_extended = dist(PINKY_TIP, WRIST) > dist(PINKY_MCP, WRIST) * 1.4

        return index_extended and middle_extended and ring_extended and pinky_extended

    @staticmethod
    def palm_center_px(hand_landmarks, frame_w, frame_h):
        lm = hand_landmarks.landmark
        ids = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
        x = sum(lm[i].x for i in ids) / len(ids)
        y = sum(lm[i].y for i in ids) / len(ids)
        return int(x * frame_w), int(y * frame_h)

    @staticmethod
    def pinch_distance(hand_landmarks):
        lm = hand_landmarks.landmark
        return math.hypot(lm[THUMB_TIP].x - lm[INDEX_TIP].x,
                           lm[THUMB_TIP].y - lm[INDEX_TIP].y)

    def close(self):
        self._hands.close()