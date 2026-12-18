# VoiceMate - Voice Assistant

## Setup (Windows)
1. Create venv: `python -m venv venv`
2. Activate: `venv\\Scripts\\activate`
3. Install deps: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add your API keys.
5. Run: `python s_to_t.py`

## Crosswalk Assistance Module
- Run: `python crosswalk_assistance.py`
- Optional env vars:
  - `GEMINI_API_KEY` for Gemini scene verification
  - `USE_GEMINI=true` to enable Gemini assistance
  - `CAMERA_INDEX=0` to choose webcam index
- Controls: press `q` to stop
- Accuracy improvements included:
  - temporal voting across recent frames
  - circle-based traffic light validation
  - crosswalk stripe plus horizontal line detection
  - more conservative hazard triggering
  - ground-path alerts for steps, curbs, potholes, and holes

## Saved Face Recognition
- Enroll a known person from webcam:
  `python face_recognition_assistance.py enroll --name "Rahul" --relation "brother"`
- Enroll from an image:
  `python face_recognition_assistance.py enroll --name "Priya" --relation "friend" --image priya.jpg`
- Recognize from webcam and speak the result:
  `python face_recognition_assistance.py recognize --speak`
- The model stores data in `known_faces/` and retrains after each new face.
- For better recognition, enroll each person with multiple clear face images from slightly different angles.

## Mobile/API Usage
- Run the backend: `python groq_server.py`
- Set `GROQ_API_KEY` in `.env` before using `/chat`.
- Set `GEMINI_API_KEY` before using `/scene/describe`.
- Optional: set `GEMINI_MODEL`, defaults to `gemini-2.5-flash`.
- Android voice commands now route to these endpoints:
  - "describe" / "what do you see" -> `POST /scene/describe`
  - "crosswalk" / "can I cross" / "traffic signal" -> `POST /crosswalk/assess`
  - "open WhatsApp" / "open maps" / "search ..." -> `POST /intent/resolve`, then Android opens the app/search locally.
- Face enrollment endpoint: `POST /faces/enroll`
  - JSON: `{ "name": "Rahul", "relation": "brother", "image_base64": "..." }`
- Face recognition endpoint: `POST /faces/recognize`
  - JSON: `{ "image_base64": "..." }`
  - Response includes `speech`, for example: `Rahul recognized. Relation: brother.`

## Notes
- Uses Google free STT, pyttsx3 TTS, OpenAI GPT (gpt-4o-mini).
- If OpenAI quota exceeded, upgrade plan or use local LLM (future).
- Say 'exit' to quit.

## Troubleshooting
- Mic permissions needed.
- Check env var loaded.
"# VoiceMate" 
"# VoiceMate" 
