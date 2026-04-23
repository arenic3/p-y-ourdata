from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import types
from urllib.request import urlretrieve

import cv2
import numpy as np

FACE_LANDMARKER_TASK_PATH = Path("models/mediapipe/face_landmarker.task")
FACE_LANDMARKER_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task"
)

#store mediapipe install
@dataclass(frozen=True)
class MediaPipeSupport:
    package: object
    solutions: object | None
    tasks_vision: object | None
    tasks_drawing_utils: object | None
    tasks_drawing_styles: object | None

#normalized handoff between tracker and features
@dataclass(frozen=True)
class FaceTrackingResult:
    feature_landmarks: object
    drawable_landmarks: object

def _import_mediapipe_support() -> MediaPipeSupport:
    previous_modules = {
        module_name: sys.modules.get(module_name)
        for module_name in ("tensorflow", "tensorflow.tools", "tensorflow.tools.docs")
    }

    doc_controls = types.SimpleNamespace(do_not_generate_docs=lambda obj: obj)
    tensorflow_module = types.ModuleType("tensorflow")
    tools_module = types.ModuleType("tensorflow.tools")
    docs_module = types.ModuleType("tensorflow.tools.docs")
    tensorflow_module.tools = tools_module
    tools_module.docs = docs_module
    docs_module.doc_controls = doc_controls

    sys.modules.update(
        {
            "tensorflow": tensorflow_module,
            "tensorflow.tools": tools_module,
            "tensorflow.tools.docs": docs_module,
        }
    )

    tasks_drawing_styles = None
    tasks_drawing_utils = None
    tasks_vision = None
    try:
        import mediapipe as mediapipe_package

        solutions = getattr(mediapipe_package, "solutions", None)
        tasks_vision = getattr(getattr(mediapipe_package, "tasks", None), "vision", None)
        if tasks_vision is not None:
            try:
                from mediapipe.tasks.python.vision import drawing_styles as imported_tasks_drawing_styles
                from mediapipe.tasks.python.vision import drawing_utils as imported_tasks_drawing_utils
            except ImportError:
                imported_tasks_drawing_styles = None
                imported_tasks_drawing_utils = None

            tasks_drawing_styles = imported_tasks_drawing_styles
            tasks_drawing_utils = imported_tasks_drawing_utils
    finally:
        for module_name, module in previous_modules.items():
            if module is None:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = module

    if solutions is None and tasks_vision is None:
        raise RuntimeError(
            "This project requires a MediaPipe build that includes either the legacy Solutions API "
            "or the newer Tasks Face Landmarker API."
        )

    return MediaPipeSupport(
        package=mediapipe_package,
        solutions=solutions,
        tasks_vision=tasks_vision,
        tasks_drawing_utils=tasks_drawing_utils,
        tasks_drawing_styles=tasks_drawing_styles,
    )

MEDIAPIPE = _import_mediapipe_support()

#import our classes methods
from sonifier.audio import AudioOutput
from sonifier.classifier import RuleBasedExpressionClassifier
from sonifier.features import ExpressionFeatures, extract_features
from sonifier.latent import LatentMapper
from sonifier.rave import BaseDecoder, build_decoder

DEFAULT_MODEL_PATH = Path("models/rave/sol_full.ts")
WINDOW_NAME = "pyourdata"
LANDMARK_CONNECTION_COLOR = (188, 188, 188)
LANDMARK_CONNECTION_THICKNESS = 1

#abstract the available face tracking backend 
class BaseFaceTracker:
    backend_name: str

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceTrackingResult | None:
        raise NotImplementedError

    def draw_landmarks(self, frame: np.ndarray, tracking_result: FaceTrackingResult) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

#backend n1
class SolutionsFaceTracker(BaseFaceTracker):
    backend_name = "solutions-face-mesh"

    def __init__(self) -> None:
        if MEDIAPIPE.solutions is None:
            raise RuntimeError("MediaPipe Solutions API is not available.")

        self._solutions = MEDIAPIPE.solutions
        self._face_mesh = self._solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._drawing_utils = self._solutions.drawing_utils
        self._connection_spec = self._drawing_utils.DrawingSpec(
            color=LANDMARK_CONNECTION_COLOR,
            thickness=LANDMARK_CONNECTION_THICKNESS,
            circle_radius=1,
        )

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceTrackingResult | None:
        del timestamp_ms
        results = self._face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]
        return FaceTrackingResult(
            feature_landmarks=face_landmarks.landmark,
            drawable_landmarks=face_landmarks,
        )

    def draw_landmarks(self, frame: np.ndarray, tracking_result: FaceTrackingResult) -> None:
        self._drawing_utils.draw_landmarks(
            image=frame,
            landmark_list=tracking_result.drawable_landmarks,
            connections=self._solutions.face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self._connection_spec,
        )

    def close(self) -> None:
        self._face_mesh.close()

#backend n2
class TasksFaceTracker(BaseFaceTracker):
    backend_name = "tasks-face-landmarker"

    def __init__(self, model_path: Path = FACE_LANDMARKER_TASK_PATH) -> None:
        if (
            MEDIAPIPE.tasks_vision is None
            or MEDIAPIPE.tasks_drawing_utils is None
            or MEDIAPIPE.tasks_drawing_styles is None
        ):
            raise RuntimeError("MediaPipe Tasks Face Landmarker API is not available.")

        resolved_model_path = ensure_face_landmarker_task(model_path)
        self._tasks_vision = MEDIAPIPE.tasks_vision
        self._drawing_utils = MEDIAPIPE.tasks_drawing_utils
        self._connection_spec = self._drawing_utils.DrawingSpec(
            color=LANDMARK_CONNECTION_COLOR,
            thickness=LANDMARK_CONNECTION_THICKNESS,
            circle_radius=1,
        )
        base_options = MEDIAPIPE.package.tasks.BaseOptions(model_asset_path=str(resolved_model_path))
        options = self._tasks_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=self._tasks_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._detector = self._tasks_vision.FaceLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceTrackingResult | None:
        mp_image = MEDIAPIPE.package.Image(
            image_format=MEDIAPIPE.package.ImageFormat.SRGB,
            data=rgb_frame,
        )
        results = self._detector.detect_for_video(mp_image, timestamp_ms)
        if not results.face_landmarks:
            return None

        face_landmarks = results.face_landmarks[0]
        return FaceTrackingResult(
            feature_landmarks=face_landmarks,
            drawable_landmarks=face_landmarks,
        )

    def draw_landmarks(self, frame: np.ndarray, tracking_result: FaceTrackingResult) -> None:
        self._drawing_utils.draw_landmarks(
            image=frame,
            landmark_list=tracking_result.drawable_landmarks,
            connections=self._tasks_vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self._connection_spec,
        )

    def close(self) -> None:
        self._detector.close()

#download to mediapipe directory
def ensure_face_landmarker_task(model_path: Path) -> Path:
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe face landmarker model -> {model_path}")
    try:
        urlretrieve(FACE_LANDMARKER_TASK_URL, model_path)
    except Exception as error:
        raise RuntimeError(
            f"Could not download the MediaPipe Face Landmarker task file to {model_path}. "
            "Connect to the internet for the first run or place face_landmarker.task there manually."
        ) from error
    return model_path

#selects the available face tracking backend
def create_face_tracker() -> BaseFaceTracker:
    if MEDIAPIPE.solutions is not None and hasattr(MEDIAPIPE.solutions, "face_mesh"):
        return SolutionsFaceTracker()
    if MEDIAPIPE.tasks_vision is not None:
        return TasksFaceTracker()
    raise RuntimeError("No compatible MediaPipe face tracking backend is available.")

#command line interface
def run_from_cli() -> None:
    parser = argparse.ArgumentParser(description="Live facial expression sonifier using MediaPipe and TorchScript RAVE.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to a TorchScript RAVE model.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index for OpenCV VideoCapture.")
    parser.add_argument("--sample-rate", type=int, default=48_000, help="Audio output sample rate.")
    parser.add_argument("--no-audio", action="store_true", help="Disable the audio output stream.")
    arguments = parser.parse_args()

    decoder = build_decoder(arguments.model)
    run_live(arguments.camera, decoder, enable_audio=not arguments.no_audio, sample_rate=arguments.sample_rate)

#app loop
def run_live(camera_index: int, decoder: BaseDecoder, enable_audio: bool, sample_rate: int) -> None:
    face_tracker = create_face_tracker()
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        face_tracker.close()
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    classifier = RuleBasedExpressionClassifier()
    mapper = LatentMapper(decoder.info.latent_channels)
    audio_output = AudioOutput(decoder, sample_rate=sample_rate) if enable_audio else None
    previous_features: ExpressionFeatures | None = None

    try:
        if audio_output is not None:
            audio_output.start()

        while True:
            success, frame = capture.read()
            if not success:
                raise RuntimeError("OpenCV failed to read from the webcam.")

            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tracking_result = face_tracker.detect(rgb_frame, time.monotonic_ns() // 1_000_000)

            if tracking_result is not None:
                features = extract_features(tracking_result.feature_landmarks, frame_width, frame_height, previous_features)
                scores = classifier.classify(features)
                latent_state = mapper.map(features, scores)

                if audio_output is not None:
                    audio_output.update(latent_state.vector, latent_state.gain)

                face_tracker.draw_landmarks(frame, tracking_result)
                draw_metrics(
                    frame,
                    decoder,
                    features,
                    scores,
                    latent_state.vector,
                    audio_enabled=audio_output is not None,
                    tracking_backend=face_tracker.backend_name,
                )
                previous_features = features
            else:
                previous_features = None
                if audio_output is not None:
                    audio_output.update(np.zeros(decoder.info.latent_channels, dtype=np.float32), 0.0)
                draw_idle_overlay(
                    frame,
                    decoder,
                    audio_enabled=audio_output is not None,
                    tracking_backend=face_tracker.backend_name,
                )

            cv2.imshow(WINDOW_NAME, frame)
            key_code = cv2.waitKey(1) & 0xFF
            if key_code in (27, ord("q")):
                break
    finally:
        if audio_output is not None:
            audio_output.stop()
        face_tracker.close()
        capture.release()
        cv2.destroyAllWindows()

#HUD
def draw_metrics(
    frame,
    decoder: BaseDecoder,
    features: ExpressionFeatures,
    scores,
    latent_vector: np.ndarray,
    audio_enabled: bool,
    tracking_backend: str,
) -> None:
    lines = [
        f"Expression: {scores.dominant_label}",
        f"Model: {decoder.info.name}",
        f"Vision: {tracking_backend}",
        f"Audio: {'on' if audio_enabled else 'off'}",
        f"happy {scores.happy:.2f} | sad {scores.sad:.2f} | angry {scores.angry:.2f} | neutral {scores.neutral:.2f}",
        f"chaotic {scores.chaotic:.2f} | confused {scores.confused:.2f} | shocked {scores.shocked:.2f}",
        (
            "mouth_open {mouth_open:.2f} | smile_curve {smile_curve:.2f} | eye_open {eye_open:.2f} | motion {motion:.2f}"
        ).format(**features.as_dict()),
        f"latent {np.array2string(latent_vector, precision=2, floatmode='fixed')}",
        "Press q or Esc to quit",
    ]
    draw_text_panel(frame, lines, color=(20, 20, 20), fill=(245, 245, 245))

#HUD
def draw_idle_overlay(frame, decoder: BaseDecoder, audio_enabled: bool, tracking_backend: str) -> None:
    lines = [
        "No face detected",
        f"Model: {decoder.info.name}",
        f"Vision: {tracking_backend}",
        f"Audio: {'on' if audio_enabled else 'off'}",
        "Center one face in the frame",
        "Press q or Esc to quit",
    ]
    draw_text_panel(frame, lines, color=(20, 20, 20), fill=(250, 240, 228))

#HUD
def draw_text_panel(frame, lines: list[str], color: tuple[int, int, int], fill: tuple[int, int, int]) -> None:
    panel_height = 28 * len(lines) + 18
    #cv2.rectangle(frame, (12, 12), (frame.shape[1] - 12, panel_height), fill, cv2.FILLED)
    for line_index, text in enumerate(lines, start=1):
        cv2.putText(
            frame,
            text,
            (24, 16 + line_index * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            1,
            cv2.LINE_AA,
        )