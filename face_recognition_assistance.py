import argparse
import base64
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    import pyttsx3
except ImportError:  # pragma: no cover
    pyttsx3 = None


DATA_DIR = Path("known_faces")
FACE_SIZE = (160, 160)
DEFAULT_THRESHOLD = 72.0


@dataclass
class FaceMatch:
    person_id: str
    confidence: float
    distance: float


class SavedFaceRecognizer:
    def __init__(self, data_dir: Path = DATA_DIR, threshold: float = DEFAULT_THRESHOLD, enable_tts: bool = False) -> None:
        self.data_dir = Path(data_dir)
        self.images_dir = self.data_dir / "images"
        self.model_path = self.data_dir / "face_model.yml"
        self.metadata_path = self.data_dir / "metadata.json"
        self.threshold = threshold
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.recognizer = self._create_recognizer()
        self.metadata: dict[str, dict[str, str]] = {}
        self.tts = pyttsx3.init() if enable_tts and pyttsx3 else None

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._load_metadata()
        self._load_model()

    def _create_recognizer(self):
        if not hasattr(cv2, "face"):
            raise RuntimeError(
                "OpenCV face recognizer is unavailable. Install opencv-contrib-python from requirements.txt."
            )
        return cv2.face.LBPHFaceRecognizer_create(radius=2, neighbors=8, grid_x=8, grid_y=8)

    def _load_metadata(self) -> None:
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _save_metadata(self) -> None:
        self.metadata_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    def _load_model(self) -> None:
        if self.model_path.exists() and self.metadata:
            self.recognizer.read(str(self.model_path))

    def enroll_from_file(self, image_path: str, person_id: str) -> str:
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
        return self.enroll_frame(frame, person_id)

    def enroll_from_base64(self, image_base64: str, person_id: str) -> str:
        frame = decode_base64_image(image_base64)
        return self.enroll_frame(frame, person_id)

    def enroll_frame(self, frame: np.ndarray, person_id: str) -> str:
        person_id = person_id.strip()
        if not person_id:
            raise ValueError("Person ID is required.")

        face = self._largest_face(frame)
        label = self._next_label()
        person_dir = self.images_dir / str(label)
        person_dir.mkdir(parents=True, exist_ok=True)
        image_path = person_dir / f"{int(time.time() * 1000)}.png"
        cv2.imwrite(str(image_path), face)

        self.metadata[str(label)] = {
            "person_id": person_id,
            "image_path": str(image_path).replace("\\", "/"),
        }
        self._save_metadata()
        self.train()
        return "Face model synced for recognition."

    def recognize_from_file(self, image_path: str) -> Optional[FaceMatch]:
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")
        return self.recognize_frame(frame)

    def recognize_from_base64(self, image_base64: str) -> Optional[FaceMatch]:
        frame = decode_base64_image(image_base64)
        return self.recognize_frame(frame)

    def recognize_frame(self, frame: np.ndarray) -> Optional[FaceMatch]:
        if not self.model_path.exists() or not self.metadata:
            return None

        face = self._largest_face(frame)
        label, distance = self.recognizer.predict(face)
        if distance > self.threshold:
            return None

        person = self.metadata.get(str(label))
        if not person:
            return None

        confidence = max(0.0, min(1.0, 1.0 - (distance / self.threshold)))
        return FaceMatch(
            person_id=person.get("person_id", str(label)),
            confidence=confidence,
            distance=float(distance),
        )

    def list_people(self) -> list[dict[str, str]]:
        people: list[dict[str, str]] = []
        for label, person in sorted(self.metadata.items(), key=lambda item: int(item[0])):
            image_path = person.get("image_path", "")
            if not image_path:
                person_dir = self.images_dir / label
                first_image = next(person_dir.glob("*.png"), None) if person_dir.exists() else None
                image_path = str(first_image).replace("\\", "/") if first_image else ""
            people.append({
                "id": label,
                "person_id": person.get("person_id", label),
                "image_path": image_path,
            })
        return people

    def delete_person(self, person_id: str) -> str:
        """Delete all face images and metadata for a saved person, then retrain."""
        person_id = person_id.strip()
        labels = [
            label for label, person in self.metadata.items()
            if person.get("person_id", "") == person_id or label == person_id
        ]
        if not labels:
            raise ValueError("Saved face was not found.")

        for label in labels:
            person_dir = self.images_dir / label
            if person_dir.exists():
                shutil.rmtree(person_dir)
            self.metadata.pop(label, None)

        self._save_metadata()
        self.recognizer = self._create_recognizer()
        if self.metadata:
            self.train()
        elif self.model_path.exists():
            self.model_path.unlink()
        return "Saved face data deleted."

    def train(self) -> None:
        faces: list[np.ndarray] = []
        labels: list[int] = []

        for label_text in self.metadata:
            person_dir = self.images_dir / label_text
            if not person_dir.exists():
                continue
            for image_path in person_dir.glob("*.png"):
                face = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                if face is None:
                    continue
                faces.append(cv2.resize(face, FACE_SIZE))
                labels.append(int(label_text))

        if not faces:
            raise RuntimeError("No saved face images found.")

        self.recognizer.train(faces, np.array(labels))
        self.recognizer.write(str(self.model_path))

    def speak_match(self, match: Optional[FaceMatch]) -> str:
        if match:
            message = "Known face recognized."
        else:
            message = "Unknown person."

        if self.tts:
            self.tts.say(message)
            self.tts.runAndWait()
        return message

    def _largest_face(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            raise ValueError("No clear face found. Move closer and face the camera.")

        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        face = gray[y : y + h, x : x + w]
        return cv2.resize(face, FACE_SIZE)

    def _next_label(self) -> int:
        if not self.metadata:
            return 1
        return max(int(label) for label in self.metadata.keys()) + 1


def decode_base64_image(image_base64: str) -> np.ndarray:
    if "," in image_base64:
        image_base64 = image_base64.split(",", 1)[1]
    raw = base64.b64decode(image_base64)
    data = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image data.")
    return frame


def capture_camera_frame(camera_index: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(camera_index)
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Camera frame unavailable.")
        return frame
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll and recognize saved faces for VoiceMate.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll = subparsers.add_parser("enroll", help="Enroll a known face from camera or image.")
    enroll.add_argument("--person-id", required=True)
    enroll.add_argument("--image")
    enroll.add_argument("--camera", type=int, default=0)

    recognize = subparsers.add_parser("recognize", help="Recognize a face from camera or image.")
    recognize.add_argument("--image")
    recognize.add_argument("--camera", type=int, default=0)
    recognize.add_argument("--speak", action="store_true")

    args = parser.parse_args()
    recognizer = SavedFaceRecognizer(enable_tts=getattr(args, "speak", False))

    if args.command == "enroll":
        if args.image:
            message = recognizer.enroll_from_file(args.image, args.person_id)
        else:
            message = recognizer.enroll_frame(capture_camera_frame(args.camera), args.person_id)
        print(message)
    elif args.command == "recognize":
        if args.image:
            match = recognizer.recognize_from_file(args.image)
        else:
            match = recognizer.recognize_frame(capture_camera_frame(args.camera))
        print(recognizer.speak_match(match))


if __name__ == "__main__":
    main()
