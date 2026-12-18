import os
import re
import json
from urllib.parse import urlencode
from urllib.request import urlopen

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from groq import Groq
from google.genai import Client, types

from crosswalk_assistance import (
    SceneAssessment,
    build_voice_message,
    combine_assessment,
    detect_crosswalk,
    detect_hazard,
    detect_path_drop_off,
    detect_traffic_signal,
    preprocess_frame,
)
from face_recognition_assistance import SavedFaceRecognizer, decode_base64_image
try:
    from predict_fast import predict
    INTENT_MODEL_ERROR = ""
except Exception as exc:
    predict = None
    INTENT_MODEL_ERROR = str(exc)


load_dotenv(os.path.join(os.path.dirname(__file__), "server_config", ".env"), override=True)


def remove_dead_local_proxy_env():
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        value = os.getenv(name, "")
        if "127.0.0.1:9" in value or "localhost:9" in value:
            os.environ.pop(name, None)


remove_dead_local_proxy_env()

app = Flask(__name__)
client = Groq(api_key=os.getenv("GROQ_API_KEY", ""))
face_recognizer = SavedFaceRecognizer()
crosswalk_subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=False)
crosswalk_ai_cache = None
crosswalk_ai_last_at = 0.0


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    return Client(api_key=api_key)


def verify_crosswalk_scene(frame):
    """Use vision for signal and traffic details that color and motion CV cannot verify."""
    global crosswalk_ai_cache, crosswalk_ai_last_at
    import time

    now = time.time()
    if crosswalk_ai_cache is not None and now - crosswalk_ai_last_at < 3.0:
        return crosswalk_ai_cache

    gemini_client = get_gemini_client()
    if not gemini_client:
        return None
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    if not ok:
        return None

    prompt = (
        "Analyze this road crossing image from a blind pedestrian's viewpoint. Return JSON only with keys: "
        "road_context (true only if an outdoor road, street, walkable path, route, sidewalk, lane, or crossing area is clearly visible; a room, floor, table, doorway, or indoor hallway is false), "
        "signal_state (red, green, unknown), crosswalk_visible (true or false), "
        "vehicle_status (approaching, stopped, none, unknown), vehicle_count (integer), "
        "vehicle_direction (left, right, toward_user, away, unknown), hazard_detected (true or false), "
        "obstacle_label (short object name), obstacle_distance_m (estimated distance in meters, or -1 if unknown), "
        "obstacle_direction (left, right, center, unknown), hazard_reason (short string), confidence (0 to 1). "
        "Only mark a pedestrian signal green or red when it is clearly visible. "
        "Mark a vehicle approaching only when its position or motion suggests it may enter the crossing. "
        "Be conservative and never say it is safe to cross."
    )
    try:
        part = types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg")
        response = gemini_client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=[prompt, part],
        )
        text = (response.text or "").replace("```json", "").replace("```", "").strip()
        payload = json.loads(text)
        result = SceneAssessment(
            signal_state=str(payload.get("signal_state", "unknown")).lower(),
            crosswalk_visible=bool(payload.get("crosswalk_visible", False)),
            road_context=bool(payload.get("road_context", False)),
            vehicle_status=str(payload.get("vehicle_status", "unknown")).lower(),
            vehicle_count=int(payload.get("vehicle_count", 0) or 0),
            vehicle_direction=str(payload.get("vehicle_direction", "unknown")).lower(),
            obstacle_label=str(payload.get("obstacle_label", "obstacle")),
            obstacle_distance_m=float(payload.get("obstacle_distance_m", -1.0) or -1.0),
            obstacle_direction=str(payload.get("obstacle_direction", "unknown")).lower(),
            hazard_detected=bool(payload.get("hazard_detected", False)),
            hazard_reason=str(payload.get("hazard_reason", "")),
            confidence=float(payload.get("confidence", 0.0) or 0.0),
        )
        crosswalk_ai_cache = result
        crosswalk_ai_last_at = now
        return result
    except Exception as exc:
        print("CROSSWALK VISION CHECK SKIPPED:", exc)
        return None


def friendly_scene_error(error):
    message = str(error)
    lowered = message.lower()
    if "reported as leaked" in lowered or "permission_denied" in lowered:
        return "Scene description failed: Gemini API key was rejected. Create a new Gemini API key and update GEMINI_API_KEY."
    if "api key" in lowered:
        return "Scene description failed: Check GEMINI_API_KEY in the backend .env file."
    return f"Scene description failed: {message}"


def clean_voice_response(text):
    """Keep chat replies natural for speech output and the small conversation view."""
    cleaned = (text or "").replace("```", "")
    cleaned = re.sub(r"[*_`#]", "", cleaned)
    cleaned = cleaned.replace("|", ". ").replace("---", "")
    cleaned = re.sub(r"^\s*[-•]\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "I could not find a useful answer."


@app.route("/", methods=["GET"])
def home():
    return "Groq AI Server Running"


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True)
        user_message = data.get("message") or data.get("text") or ""

        if not user_message:
            return jsonify({"reply": "No input received"})

        if not os.getenv("GROQ_API_KEY"):
            return jsonify({"reply": "Server is missing GROQ_API_KEY"})

        messages = [{"role": "system", "content": (
            "You are VoiceMate, a concise voice assistant for a visually impaired user. "
            "Answer only the user's question. Give the most useful facts first in 1 to 3 short sentences. "
            "Use plain spoken language. Never use Markdown, tables, headings, bullets, asterisks, pipes, "
            "or explanations of how to use an app unless the user explicitly asks for instructions. "
            "Use recent conversation context to understand words like it, that, there, and then. "
            "Do not invent live weather, location, or current facts; say briefly when live data is unavailable."
        )}]
        for item in (data.get("history") or [])[-12:]:
            role = item.get("role") if isinstance(item, dict) else None
            content = item.get("content", "").strip() if isinstance(item, dict) else ""
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        if messages[-1].get("content") != user_message:
            messages.append({"role": "user", "content": user_message})

        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            messages=messages,
        )

        ai_reply = clean_voice_response(response.choices[0].message.content)
        return jsonify({"reply": ai_reply})
    except Exception as e:
        print("CHAT ERROR:", e)
        return jsonify({"reply": f"Server error: {e}"}), 400


@app.route("/scene/describe", methods=["POST"])
def describe_scene():
    try:
        data = request.get_json(force=True)
        image_base64 = data.get("image_base64") or data.get("image")
        if not image_base64:
            return jsonify({"ok": False, "speech": "No image received"}), 400
        gemini_client = get_gemini_client()
        if not gemini_client:
            return jsonify({"ok": False, "speech": "Server is missing GEMINI_API_KEY"}), 400

        frame = decode_base64_image(image_base64)
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return jsonify({"ok": False, "speech": "Could not read camera image"}), 400

        prompt = (
            "You are answering a camera question for a visually impaired user. "
            f"User question: {data.get('question') or 'What is in front of me?'} "
            "Answer that question directly in one or two short spoken sentences. "
            "Mention only clearly visible relevant objects, distances, obstacles, text, people, vehicles, water, doors, "
            "stairs, or hazards. Distinguish a bottle or container from water inside it; do not claim water is present "
            "unless water is visibly identifiable. Say 'I cannot clearly see that' when uncertain. Do not use Markdown, lists, tables, "
            "headings, asterisks, or unnecessary scene narration."
        )
        part = types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg")
        response = gemini_client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=[prompt, part],
        )
        speech = clean_voice_response(response.text or "No scene description returned.")
        return jsonify({"ok": True, "speech": speech})
    except Exception as e:
        print("SCENE DESCRIPTION ERROR:", e)
        return jsonify({"ok": False, "speech": friendly_scene_error(e)}), 400


@app.route("/weather", methods=["POST"])
def weather():
    try:
        data = request.get_json(force=True)
        latitude = float(data.get("latitude"))
        longitude = float(data.get("longitude"))
        query = urlencode({
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            "timezone": "auto",
        })
        with urlopen(f"https://api.open-meteo.com/v1/forecast?{query}", timeout=6) as response:
            result = json.loads(response.read().decode("utf-8"))
        current = result.get("current", {})
        code = int(current.get("weather_code", -1))
        descriptions = {
            0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
            45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle",
            55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
            71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers",
            81: "rain showers", 82: "heavy rain showers", 95: "thunderstorms",
            96: "thunderstorms with hail", 99: "thunderstorms with hail",
        }
        condition = descriptions.get(code, "uncertain conditions")
        speech = (
            f"It is {current.get('temperature_2m', 'unknown')} degrees Celsius and {condition}. "
            f"Feels like {current.get('apparent_temperature', 'unknown')} degrees, "
            f"with {current.get('relative_humidity_2m', 'unknown')} percent humidity "
            f"and wind at {current.get('wind_speed_10m', 'unknown')} kilometers per hour."
        )
        return jsonify({"ok": True, "speech": speech})
    except Exception as e:
        print("WEATHER ERROR:", e)
        return jsonify({"ok": False, "speech": "Live weather is unavailable right now."}), 400


@app.route("/crosswalk/assess", methods=["POST"])
def assess_crosswalk():
    try:
        data = request.get_json(force=True)
        image_base64 = data.get("image_base64") or data.get("image")
        if not image_base64:
            return jsonify({"ok": False, "speech": "No image received"}), 400

        frame = decode_base64_image(image_base64)
        processed = preprocess_frame(frame)
        vision_result = verify_crosswalk_scene(processed)
        assessment = combine_assessment(
            detect_traffic_signal(processed),
            detect_crosswalk(processed),
            detect_hazard(processed, crosswalk_subtractor),
            detect_path_drop_off(processed),
            vision_result,
        )
        if vision_result is None or not vision_result.road_context:
            assessment.road_context = False
            assessment.hazard_detected = False
            assessment.hazard_reason = ""
            assessment.vehicle_status = "unknown"
            assessment.vehicle_count = 0
            assessment.vehicle_direction = "unknown"
        else:
            # A moving vehicle is urgent. A stationary object is urgent only when
            # the vision model estimates it is close enough to collide with.
            near_obstacle = 0 < vision_result.obstacle_distance_m <= 0.45
            approaching_vehicle = vision_result.vehicle_status == "approaching"
            assessment.hazard_detected = approaching_vehicle or (vision_result.hazard_detected and near_obstacle)
            assessment.hazard_reason = vision_result.hazard_reason if assessment.hazard_detected else ""
            assessment.vehicle_status = vision_result.vehicle_status
            assessment.vehicle_count = vision_result.vehicle_count
            assessment.vehicle_direction = vision_result.vehicle_direction
            assessment.obstacle_label = vision_result.obstacle_label
            assessment.obstacle_distance_m = vision_result.obstacle_distance_m
            assessment.obstacle_direction = vision_result.obstacle_direction
        speech = build_voice_message(assessment)
        return jsonify({
            "ok": True,
            "speech": speech,
            "signal_state": assessment.signal_state,
            "crosswalk_visible": assessment.crosswalk_visible,
            "road_context": assessment.road_context,
            "vehicle_status": assessment.vehicle_status,
            "vehicle_count": assessment.vehicle_count,
            "vehicle_direction": assessment.vehicle_direction,
            "obstacle_label": assessment.obstacle_label,
            "obstacle_distance_m": assessment.obstacle_distance_m,
            "obstacle_direction": assessment.obstacle_direction,
            "hazard_detected": assessment.hazard_detected,
            "hazard_reason": assessment.hazard_reason,
            "confidence": assessment.confidence,
            "summary": assessment.summary,
        })
    except Exception as e:
        print("CROSSWALK ERROR:", e)
        return jsonify({"ok": False, "speech": "Crosswalk assessment failed"}), 400


@app.route("/intent/resolve", methods=["POST"])
def resolve_intent():
    try:
        data = request.get_json(force=True)
        text = (data.get("text") or data.get("message") or "").strip()
        if not text:
            return jsonify({"ok": False, "speech": "No command received"}), 400

        lower_text = text.lower()
        if "search" in lower_text:
            query = lower_text.replace("search", "").replace("google", "").strip()
            return jsonify({"ok": True, "intent": "SEARCH", "target": query, "speech": f"Searching for {query}"})

        if predict is None:
            # Keep basic app commands usable while the optional ML dependencies are repaired.
            if "open" in lower_text and "chrome" in lower_text:
                predicted = "OPEN_CHROME"
            elif "open" in lower_text and "whatsapp" in lower_text:
                predicted = "OPEN_WHATSAPP"
            elif "open" in lower_text and "youtube" in lower_text:
                predicted = "OPEN_YOUTUBE"
            elif "play" in lower_text and "music" in lower_text:
                predicted = "PLAY_MUSIC"
            elif "stop" in lower_text and "music" in lower_text:
                predicted = "STOP_MUSIC"
            else:
                return jsonify({"ok": False, "speech": "Intent model is unavailable. Install the backend requirements."}), 503
        else:
            predicted = predict(text)
        pieces = predicted.split("_", 1)
        action = pieces[0] if pieces else "UNKNOWN"
        target = pieces[1] if len(pieces) > 1 else ""
        speech = f"{action.lower()} {target.lower()}".strip() if action != "UNKNOWN" else "Command not understood"
        return jsonify({"ok": True, "intent": action, "target": target, "speech": speech})
    except Exception as e:
        print("INTENT ERROR:", e)
        return jsonify({"ok": False, "speech": "Intent resolution failed"}), 400


@app.route("/faces/enroll", methods=["POST"])
def enroll_face():
    try:
        data = request.get_json(force=True)
        image_base64 = data.get("image_base64") or data.get("image")
        person_id = data.get("person_id", "")

        if not image_base64:
            return jsonify({"ok": False, "message": "No image received"}), 400

        message = face_recognizer.enroll_from_base64(image_base64, person_id)
        return jsonify({"ok": True, "message": message})
    except Exception as e:
        print("FACE ENROLL ERROR:", e)
        return jsonify({"ok": False, "message": str(e)}), 400


@app.route("/faces/recognize", methods=["POST"])
def recognize_face():
    try:
        data = request.get_json(force=True)
        image_base64 = data.get("image_base64") or data.get("image")

        if not image_base64:
            return jsonify({"ok": False, "message": "No image received"}), 400

        match = face_recognizer.recognize_from_base64(image_base64)
        if not match:
            return jsonify({
                "ok": True,
                "recognized": False,
                "speech": "Unknown person.",
            })

        speech = "Known face recognized."
        return jsonify({
            "ok": True,
            "recognized": True,
            "person_id": match.person_id,
            "confidence": match.confidence,
            "distance": match.distance,
            "speech": speech,
        })
    except Exception as e:
        print("FACE RECOGNITION ERROR:", e)
        return jsonify({"ok": False, "message": str(e)}), 400


@app.route("/faces/delete", methods=["POST"])
def delete_face():
    try:
        data = request.get_json(force=True)
        person_id = (data.get("person_id") or data.get("id") or "").strip()
        if not person_id:
            return jsonify({"ok": False, "message": "Person ID is required"}), 400

        message = face_recognizer.delete_person(person_id)
        return jsonify({"ok": True, "message": message})
    except Exception as e:
        print("FACE DELETE ERROR:", e)
        return jsonify({"ok": False, "message": str(e)}), 400


@app.route("/faces", methods=["GET"])
def list_faces():
    friends = []
    for person in face_recognizer.list_people():
        image_path = person.pop("image_path", "")
        person["image_url"] = f"/faces/image/{person['id']}" if image_path else ""
        friends.append(person)
    return jsonify({"ok": True, "friends": friends})


@app.route("/faces/image/<face_id>", methods=["GET"])
def face_image(face_id):
    person = face_recognizer.metadata.get(str(face_id), {})
    image_path = person.get("image_path", "")
    if not image_path:
        person_dir = face_recognizer.images_dir / str(face_id)
        first_image = next(person_dir.glob("*.png"), None) if person_dir.exists() else None
        image_path = str(first_image) if first_image else ""
    if not image_path:
        return jsonify({"ok": False, "message": "Face image not found"}), 404
    path = os.path.abspath(image_path)
    return send_from_directory(os.path.dirname(path), os.path.basename(path))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
