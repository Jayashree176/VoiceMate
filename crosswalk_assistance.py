"""
Conservative road-crossing prototype for VoiceMate.

This is not a certified mobility aid. It never announces that it is safe to
cross and never instructs a person to cross. All detections are uncertain
computer-vision candidates that require the user to stop and reassess.
"""

import json
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pyttsx3

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

try:
    from google.genai import Client, types
except ImportError:  # pragma: no cover
    Client = None
    types = None


if load_dotenv:
    load_dotenv()


@dataclass
class SceneAssessment:
    signal_state: str = "unknown"
    crosswalk_visible: bool = False
    road_context: bool = False
    vehicle_status: str = "unknown"
    vehicle_count: int = 0
    vehicle_direction: str = "unknown"
    obstacle_label: str = "obstacle"
    obstacle_distance_m: float = -1.0
    obstacle_direction: str = "unknown"
    hazard_detected: bool = False
    hazard_reason: str = ""
    confidence: float = 0.0
    summary: str = "Crossing conditions are uncertain. Please wait."


class DetectionHistory:
    def __init__(self, size: int = 6) -> None:
        self.signal_states: deque[str] = deque(maxlen=size)
        self.crosswalk_votes: deque[bool] = deque(maxlen=size)
        self.hazard_votes: deque[bool] = deque(maxlen=size)
        self.hazard_reasons: deque[str] = deque(maxlen=size)
        self.confidences: deque[float] = deque(maxlen=size)

    def update(self, assessment: SceneAssessment) -> SceneAssessment:
        self.signal_states.append(assessment.signal_state)
        self.crosswalk_votes.append(assessment.crosswalk_visible)
        self.hazard_votes.append(assessment.hazard_detected)
        self.hazard_reasons.append(assessment.hazard_reason)
        self.confidences.append(assessment.confidence)

        stable_signal = self._majority_signal()
        crosswalk_visible = sum(self.crosswalk_votes) >= max(2, len(self.crosswalk_votes) // 2 + 1)
        hazard_detected = sum(self.hazard_votes) >= max(2, len(self.hazard_votes) // 2 + 1)
        hazard_reason = self._latest_reason() if hazard_detected else ""
        confidence = sum(self.confidences) / max(len(self.confidences), 1)

        summary = assessment.summary
        if hazard_detected:
            summary = hazard_reason or "Possible hazard detected. Stop and reassess."
        elif stable_signal == "green" and crosswalk_visible:
            summary = "Green signal-like light and crossing markings detected. Check traffic; do not rely on this system alone."
        elif stable_signal == "red":
            summary = "Red signal-like light detected. Please wait."
        elif crosswalk_visible:
            summary = "Crossing markings may be present. Signal is uncertain. Please wait and check traffic."

        return SceneAssessment(
            signal_state=stable_signal,
            crosswalk_visible=crosswalk_visible,
            hazard_detected=hazard_detected,
            hazard_reason=hazard_reason,
            confidence=confidence,
            summary=summary,
        )

    def _majority_signal(self) -> str:
        red_votes = sum(1 for state in self.signal_states if state == "red")
        green_votes = sum(1 for state in self.signal_states if state == "green")
        threshold = max(2, len(self.signal_states) // 2 + 1)
        if red_votes >= threshold and red_votes > green_votes:
            return "red"
        if green_votes >= threshold and green_votes > red_votes:
            return "green"
        return "unknown"

    def _latest_reason(self) -> str:
        for reason in reversed(self.hazard_reasons):
            if reason:
                return reason
        return "Hazard ahead."


class SpeechEngine:
    def __init__(self, min_repeat_gap: float = 2.5) -> None:
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", 165)
        self.engine.setProperty("volume", 1.0)
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.min_repeat_gap = min_repeat_gap
        self.last_spoken_text = ""
        self.last_spoken_at = 0.0
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def say(self, text: str, force: bool = False) -> None:
        now = time.time()
        if not force and text == self.last_spoken_text and now - self.last_spoken_at < self.min_repeat_gap:
            return
        self.last_spoken_text = text
        self.last_spoken_at = now
        self.queue.put(text)

    def _run(self) -> None:
        while True:
            text = self.queue.get()
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as exc:  # pragma: no cover
                print(f"Speech error: {exc}")


class GeminiVerifier:
    def __init__(self, enabled: bool = True) -> None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.enabled = bool(enabled and api_key and Client and types)
        self.client = Client(api_key=api_key) if self.enabled else None
        self.last_call_at = 0.0
        self.history: deque[SceneAssessment] = deque(maxlen=4)

    def verify(self, frame: np.ndarray) -> Optional[SceneAssessment]:
        if not self.enabled or time.time() - self.last_call_at < 2.5:
            return None

        self.last_call_at = time.time()
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None

        prompt = """
Return compact JSON only with keys:
signal_state (red|green|unknown),
crosswalk_visible (true|false),
hazard_detected (true|false),
hazard_reason (string),
confidence (0 to 1),
summary (short sentence).
Interpret from the pedestrian's viewpoint at a road crossing.
Be conservative:
- only say green if the active pedestrian-safe light is clearly visible
- only say crosswalk_visible if zebra-style or marked crossing lines are clearly present
- only say hazard_detected if a moving vehicle, bike, person, or obstacle blocks or threatens the path
- mention steps, curbs, potholes, or holes if visible on the walking surface
"""

        try:
            part = types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg")
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt, part],
            )
            text = response.text.strip().replace("```json", "").replace("```", "").strip()
            payload = json.loads(text)
            assessment = SceneAssessment(
                signal_state=str(payload.get("signal_state", "unknown")).lower(),
                crosswalk_visible=bool(payload.get("crosswalk_visible", False)),
                hazard_detected=bool(payload.get("hazard_detected", False)),
                hazard_reason=str(payload.get("hazard_reason", "")),
                confidence=float(payload.get("confidence", 0.0)),
                summary=str(payload.get("summary", "Scanning intersection.")),
            )
            self.history.append(assessment)
            return self._majority_assessment()
        except Exception as exc:
            print(f"Gemini verification skipped: {exc}")
            return None

    def _majority_assessment(self) -> Optional[SceneAssessment]:
        if not self.history:
            return None
        latest = self.history[-1]
        red_votes = sum(1 for item in self.history if item.signal_state == "red")
        green_votes = sum(1 for item in self.history if item.signal_state == "green")
        signal_state = "unknown"
        if red_votes >= 2 and red_votes > green_votes:
            signal_state = "red"
        elif green_votes >= 2 and green_votes > red_votes:
            signal_state = "green"

        crosswalk_visible = sum(1 for item in self.history if item.crosswalk_visible) >= 2
        hazard_detected = sum(1 for item in self.history if item.hazard_detected) >= 2
        hazard_reason = latest.hazard_reason if hazard_detected else ""
        confidence = sum(item.confidence for item in self.history) / len(self.history)
        return SceneAssessment(
            signal_state=signal_state,
            crosswalk_visible=crosswalk_visible,
            hazard_detected=hazard_detected,
            hazard_reason=hazard_reason,
            confidence=confidence,
            summary=latest.summary,
        )


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    resized = cv2.resize(frame, (960, 540))
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    enhanced = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def detect_traffic_signal(frame: np.ndarray) -> tuple[str, float]:
    height, width = frame.shape[:2]
    roi = frame[: int(height * 0.45), width // 3 :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    red_mask_1 = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
    red_mask_2 = cv2.inRange(hsv, (160, 100, 100), (179, 255, 255))
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)
    green_mask = cv2.inRange(hsv, (35, 60, 60), (90, 255, 255))

    red_score = score_signal_mask(red_mask)
    green_score = score_signal_mask(green_mask)

    if red_score > 0.18 and red_score > green_score * 1.2:
        return "red", min(1.0, red_score)
    if green_score > 0.18 and green_score > red_score * 1.2:
        return "green", min(1.0, green_score)
    return "unknown", max(red_score, green_score)


def score_signal_mask(mask: np.ndarray) -> float:
    blurred = cv2.GaussianBlur(mask, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=25,
        param1=80,
        param2=12,
        minRadius=4,
        maxRadius=30,
    )

    best_score = 0.0
    if circles is None:
        return 0.0

    for circle in np.round(circles[0, :]).astype(int):
        x, y, radius = circle
        x1 = max(0, x - radius)
        y1 = max(0, y - radius)
        x2 = min(mask.shape[1], x + radius)
        y2 = min(mask.shape[0], y + radius)
        patch = mask[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        fill_ratio = cv2.countNonZero(patch) / patch.size
        score = fill_ratio * min(radius / 12.0, 1.0)
        best_score = max(best_score, score)
    return float(best_score)


def detect_crosswalk(frame: np.ndarray) -> tuple[bool, float]:
    height, width = frame.shape[:2]
    roi = frame[int(height * 0.5) :, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, 190, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(binary, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=50, maxLineGap=20)

    horizontal_lines = 0
    stripe_count = 0
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 500:
            continue
        aspect_ratio = w / max(h, 1)
        if 2.5 < aspect_ratio < 12:
            stripe_count += 1

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 20 or angle > 160:
                horizontal_lines += 1

    confidence = min(1.0, (stripe_count / 6.0) * 0.7 + (horizontal_lines / 10.0) * 0.3)
    return stripe_count >= 3 and horizontal_lines >= 2, confidence


def detect_hazard(frame: np.ndarray, subtractor: cv2.BackgroundSubtractor) -> tuple[bool, str, float]:
    height, width = frame.shape[:2]
    roi = frame[int(height * 0.3) :, :]
    fg_mask = subtractor.apply(roi)
    fg_mask = cv2.GaussianBlur(fg_mask, (7, 7), 0)
    _, fg_mask = cv2.threshold(fg_mask, 225, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    moving_object_area = 0
    centered_threat = False

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 2500:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        moving_object_area += int(area)
        center_x = x + (w / 2)
        near_bottom = (y + h) > roi.shape[0] * 0.45
        if width * 0.2 < center_x < width * 0.8 and near_bottom:
            centered_threat = True

    coverage = moving_object_area / max(roi.shape[0] * roi.shape[1], 1)
    if centered_threat and coverage > 0.025:
        return True, "Vehicle or obstacle approaching ahead.", min(1.0, coverage * 8)
    if coverage > 0.06:
        return True, "Obstacle movement detected near the crossing.", min(1.0, coverage * 8)
    return False, "", coverage * 8


def detect_path_drop_off(frame: np.ndarray) -> tuple[bool, str, float]:
    height, width = frame.shape[:2]
    roi = frame[int(height * 0.62) :, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    edges = cv2.Canny(blurred, 60, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=45, minLineLength=60, maxLineGap=18)

    step_score = 0.0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if 55 < angle < 125:
                line_length = float(np.hypot(x2 - x1, y2 - y1))
                center_y = (y1 + y2) / 2
                if center_y > roi.shape[0] * 0.15:
                    step_score = max(step_score, min(1.0, line_length / 120.0))

    dark_mask = cv2.inRange(blurred, 0, 55)
    dark_mask = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=2,
    )
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hole_score = 0.0
    hole_reason = ""
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 900:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if y < roi.shape[0] * 0.1:
            continue
        aspect_ratio = w / max(h, 1)
        fill_ratio = area / max(w * h, 1)
        centered = width * 0.18 < (x + w / 2) < width * 0.82
        if 0.5 < aspect_ratio < 2.6 and fill_ratio > 0.45 and centered:
            hole_score = max(hole_score, min(1.0, area / 12000.0))
            hole_reason = "Hole or pothole detected in the path."

    if step_score > 0.6:
        return True, "Step or curb detected ahead.", step_score
    if hole_score > 0.22:
        return True, hole_reason, hole_score
    return False, "", max(step_score, hole_score)


def combine_assessment(
    local_signal: tuple[str, float],
    local_crosswalk: tuple[bool, float],
    local_hazard: tuple[bool, str, float],
    path_hazard: tuple[bool, str, float],
    gemini_result: Optional[SceneAssessment],
) -> SceneAssessment:
    signal_state, signal_confidence = local_signal
    crosswalk_visible, crosswalk_confidence = local_crosswalk
    hazard_detected, hazard_reason, hazard_confidence = local_hazard
    path_hazard_detected, path_hazard_reason, path_hazard_confidence = path_hazard

    if path_hazard_detected and path_hazard_confidence >= hazard_confidence:
        hazard_detected = True
        hazard_reason = path_hazard_reason
        hazard_confidence = path_hazard_confidence

    assessment = SceneAssessment(
        signal_state=signal_state,
        crosswalk_visible=crosswalk_visible,
        road_context=False,
        vehicle_status="approaching" if hazard_detected else "unknown",
        hazard_detected=hazard_detected,
        hazard_reason=hazard_reason,
        confidence=max(signal_confidence, crosswalk_confidence, hazard_confidence),
    )

    if gemini_result and gemini_result.confidence >= 0.55:
        if assessment.signal_state == "unknown":
            assessment.signal_state = gemini_result.signal_state
        assessment.crosswalk_visible = assessment.crosswalk_visible or gemini_result.crosswalk_visible
        assessment.road_context = gemini_result.road_context
        if gemini_result.vehicle_status != "unknown":
            assessment.vehicle_status = gemini_result.vehicle_status
        assessment.vehicle_count = max(assessment.vehicle_count, gemini_result.vehicle_count)
        if gemini_result.vehicle_direction != "unknown":
            assessment.vehicle_direction = gemini_result.vehicle_direction
        assessment.hazard_detected = assessment.hazard_detected or gemini_result.hazard_detected
        if not assessment.hazard_reason:
            assessment.hazard_reason = gemini_result.hazard_reason
        assessment.confidence = max(assessment.confidence, gemini_result.confidence)

    if assessment.hazard_detected:
        assessment.summary = assessment.hazard_reason or "Possible hazard detected. Please stop and reassess."
    elif assessment.signal_state == "green" and assessment.crosswalk_visible:
        assessment.summary = "Green signal-like light and crossing markings detected. Check traffic; do not rely on this system alone."
    elif assessment.signal_state == "red":
        assessment.summary = "Red signal-like light detected. Please wait."
    elif assessment.crosswalk_visible:
        assessment.summary = "Crossing markings may be present. Signal is uncertain. Please wait."
    else:
        assessment.summary = "Crossing conditions are uncertain. Please wait."

    return assessment


def build_voice_message(assessment: SceneAssessment) -> str:
    if not assessment.road_context:
        return "No road or path is visible. Crosswalk guidance is paused."
    if assessment.signal_state == "red":
        return "Red signal-like light detected. Please wait."
    if assessment.vehicle_status == "approaching" or assessment.hazard_detected:
        return f"Warning. {assessment.hazard_reason or 'A vehicle may be approaching. Stop and wait.'}"
    if assessment.signal_state == "green" and assessment.crosswalk_visible:
        return "Green pedestrian signal and crossing detected. Check for traffic, then take one step forward and reassess."
    if assessment.crosswalk_visible:
        return "Possible crossing detected. Signal uncertain. Please wait and check traffic."
    if assessment.signal_state == "green":
        return "Green pedestrian signal-like light detected, but the crossing is not clear. Please wait and reassess."
    return "No immediate vehicle detected. Stop and scan left and right before crossing."


def draw_overlay(frame: np.ndarray, assessment: SceneAssessment) -> np.ndarray:
    color = (0, 255, 0)
    if assessment.hazard_detected:
        color = (0, 0, 255)
    elif assessment.signal_state == "red":
        color = (0, 0, 255)
    elif assessment.signal_state == "unknown":
        color = (0, 215, 255)

    output = frame.copy()
    cv2.putText(output, f"Signal: {assessment.signal_state}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(
        output,
        f"Crosswalk: {'yes' if assessment.crosswalk_visible else 'no'}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )
    cv2.putText(
        output,
        f"Hazard: {'yes' if assessment.hazard_detected else 'no'}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )
    cv2.putText(output, assessment.summary, (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return output


def main() -> None:
    camera_index = int(os.getenv("CAMERA_INDEX", "0"))
    use_gemini = os.getenv("USE_GEMINI", "true").lower() == "true"

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Unable to open camera. Check CAMERA_INDEX or webcam permissions.")

    speech = SpeechEngine()
    gemini = GeminiVerifier(enabled=use_gemini)
    subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=False)
    history = DetectionHistory(size=6)

    print("Crosswalk assistance started. Press Q to quit.")
    speech.say("Crosswalk assistance started.", force=True)

    frame_count = 0
    last_announced_message = ""
    last_announcement_at = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame unavailable.")
                break

            frame_count += 1
            processed = preprocess_frame(frame)
            local_signal = detect_traffic_signal(processed)
            local_crosswalk = detect_crosswalk(processed)
            local_hazard = detect_hazard(processed, subtractor)
            path_hazard = detect_path_drop_off(processed)
            gemini_result = gemini.verify(processed) if frame_count % 10 == 0 else None

            assessment = combine_assessment(local_signal, local_crosswalk, local_hazard, path_hazard, gemini_result)
            assessment = history.update(assessment)
            voice_message = build_voice_message(assessment)

            now = time.time()
            if voice_message != last_announced_message or now - last_announcement_at > 5:
                speech.say(voice_message)
                last_announced_message = voice_message
                last_announcement_at = now

            overlay = draw_overlay(processed, assessment)
            cv2.imshow("Crosswalk Assistance", overlay)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        speech.say("Crosswalk assistance stopped.", force=True)


if __name__ == "__main__":
    main()
