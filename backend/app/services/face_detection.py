from __future__ import annotations

import time
import os
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')


@dataclass
class FaceDetection:
    bbox: list[float]
    confidence: float


@dataclass
class DetectorResult:
    name: str
    latency_ms: float
    detections: list[FaceDetection]


class FaceDetectionEngine:
    def __init__(self) -> None:
        self.detectors: dict[str, Callable[[np.ndarray], list[FaceDetection]]] = {}
        self.selected_detector_name: str | None = None
        self._initialized = False

    def _initialize_detectors(self) -> None:
        if self._initialized:
            return

        # MTCNN detector
        try:
            from mtcnn import MTCNN

            mtcnn = MTCNN()

            def mtcnn_detect(rgb_frame: np.ndarray) -> list[FaceDetection]:
                detections: list[FaceDetection] = []
                results = mtcnn.detect_faces(rgb_frame)
                for item in results:
                    confidence = float(item.get('confidence', 0.0))
                    if confidence <= 0:
                        continue
                    x, y, w, h = item.get('box', [0, 0, 0, 0])
                    detections.append(
                        FaceDetection(
                            bbox=[float(x), float(y), float(x + w), float(y + h)],
                            confidence=confidence,
                        )
                    )
                return detections

            self.detectors['MTCNN'] = mtcnn_detect
        except Exception:
            pass

        self._initialized = True

        # RetinaFace detector
        try:
            from retinaface import RetinaFace

            def retina_detect(rgb_frame: np.ndarray) -> list[FaceDetection]:
                bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
                faces = RetinaFace.detect_faces(bgr)
                if not isinstance(faces, dict):
                    return []
                detections: list[FaceDetection] = []
                for _, face in faces.items():
                    area = face.get('facial_area', [])
                    if len(area) != 4:
                        continue
                    x1, y1, x2, y2 = area
                    score = float(face.get('score', 0.0))
                    detections.append(
                        FaceDetection(
                            bbox=[float(x1), float(y1), float(x2), float(y2)],
                            confidence=score,
                        )
                    )
                return detections

            self.detectors['RetinaFace'] = retina_detect
        except Exception:
            pass

        # YOLO face detector
        try:
            from ultralytics import YOLO

            yolo = YOLO('yolov8n-face.pt')

            def yolo_detect(rgb_frame: np.ndarray) -> list[FaceDetection]:
                results = yolo(rgb_frame, verbose=False)
                detections: list[FaceDetection] = []
                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        xyxy = box.xyxy.cpu().numpy().tolist()[0]
                        conf = float(box.conf.cpu().numpy().tolist()[0])
                        detections.append(FaceDetection(bbox=[float(v) for v in xyxy], confidence=conf))
                return detections

            self.detectors['YOLOFace'] = yolo_detect
        except Exception:
            pass

        # OpenCV Haar Cascade fallback (ships with opencv-python).
        try:
            cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                raise RuntimeError('Unable to load Haar cascade model')

            def haar_detect(rgb_frame: np.ndarray) -> list[FaceDetection]:
                gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
                faces = cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(30, 30),
                )
                detections: list[FaceDetection] = []
                for x, y, w, h in faces:
                    detections.append(
                        FaceDetection(
                            bbox=[float(x), float(y), float(x + w), float(y + h)],
                            confidence=0.6,
                        )
                    )
                return detections

            self.detectors['HaarCascade'] = haar_detect
        except Exception:
            pass

    def _score(self, detections: list[FaceDetection], latency_ms: float) -> float:
        if latency_ms <= 0:
            return 0.0
        if not detections:
            return 0.0
        avg_conf = float(np.mean([d.confidence for d in detections]))
        return (len(detections) * avg_conf) / latency_ms

    def benchmark(self, rgb_frame: np.ndarray, repeat: int = 3) -> list[DetectorResult]:
        results: list[DetectorResult] = []
        for name, detector in self.detectors.items():
            latencies: list[float] = []
            detections: list[FaceDetection] = []
            for _ in range(repeat):
                start = time.perf_counter()
                dets = detector(rgb_frame)
                elapsed_ms = (time.perf_counter() - start) * 1000
                latencies.append(elapsed_ms)
                if len(dets) > len(detections):
                    detections = dets
            avg_latency = float(np.mean(latencies))
            results.append(DetectorResult(name=name, latency_ms=avg_latency, detections=detections))
        return results

    def select_best_detector(self, rgb_frame: np.ndarray) -> str:
        if not self._initialized:
            self._initialize_detectors()
        if not self.detectors:
            raise RuntimeError('No face detector available. Install mtcnn, retina-face, or ultralytics.')

        benchmark_results = self.benchmark(rgb_frame)
        if not benchmark_results:
            raise RuntimeError('Face detector benchmark failed.')

        best = max(benchmark_results, key=lambda item: self._score(item.detections, item.latency_ms))
        self.selected_detector_name = best.name
        return best.name

    def detect_faces(self, rgb_frame: np.ndarray) -> tuple[str, list[FaceDetection]]:
        if not self._initialized:
            self._initialize_detectors()
        if self.selected_detector_name is None:
            self.select_best_detector(rgb_frame)

        assert self.selected_detector_name is not None
        detector = self.detectors[self.selected_detector_name]
        detections = detector(rgb_frame)

        # If selected detector fails on frame, retry with benchmark fallback.
        if not detections and len(self.detectors) > 1:
            self.select_best_detector(rgb_frame)
            detector = self.detectors[self.selected_detector_name]
            detections = detector(rgb_frame)

        return self.selected_detector_name, detections


face_detection_engine = FaceDetectionEngine()
