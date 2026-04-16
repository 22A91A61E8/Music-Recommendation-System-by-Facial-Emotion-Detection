from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import requests
import timm
import torch
from PIL import Image
from torchvision import transforms

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class EmotionModelService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.device = self._resolve_device()
        self.model: torch.nn.Module | None = None
        self.cv_model: cv2.dnn_Net | None = None
        self.active_backend: str | None = None
        self.backend_preference = self.settings.emotion_model_backend.lower()
        self.class_names = self.settings.class_names
        self.img_size = self.settings.model_img_size
        self.architecture = 'tf_efficientnet_b3_ns'
        self._lock = Lock()
        self.temperature = 0.9
        self.cv_input_name = 'data'
        self.cv_output_names = ['label']
        self.cv_source_labels = ['angry', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
        self.cv_label_aliases = {'fearful': 'fear', 'surprised': 'surprise'}
        self._transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _resolve_device(self) -> torch.device:
        if self.settings.model_device == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')

    @staticmethod
    def _backend_root() -> Path:
        return Path(__file__).resolve().parents[2]

    def _resolve_path(self, configured_path: str) -> Path:
        path = Path(configured_path)
        if path.is_absolute():
            return path
        return (self._backend_root() / path).resolve()

    def _opencv_model_path(self) -> Path:
        return self._resolve_path(self.settings.opencv_fer_model_path)

    def _download_pretrained_model(self, destination: Path, url: str) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = destination.with_suffix(destination.suffix + '.tmp')
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with tmp_path.open('wb') as model_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        model_file.write(chunk)
        tmp_path.replace(destination)

    def _ensure_opencv_model(self) -> Path:
        model_path = self._opencv_model_path()
        if model_path.exists():
            return model_path
        logger.info('Downloading pretrained FER model from %s', self.settings.opencv_fer_model_url)
        self._download_pretrained_model(model_path, self.settings.opencv_fer_model_url)
        return model_path

    def _load_opencv_model(self) -> None:
        model_path = self._ensure_opencv_model()
        self.cv_model = cv2.dnn.readNet(str(model_path))

        cuda_requested = self.settings.model_device == 'cuda'
        cuda_available = False
        if cuda_requested:
            try:
                cuda_available = hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0
            except Exception:
                cuda_available = False

        if cuda_requested and cuda_available:
            try:
                self.cv_model.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.cv_model.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
            except Exception as exc:
                logger.warning('OpenCV CUDA backend unavailable; using CPU for FER model: %s', exc)
                self.cv_model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.cv_model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            self.cv_model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.cv_model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def _checkpoint_path(self) -> Path:
        configured = Path(self.settings.model_checkpoint_path)
        if configured.is_absolute():
            return configured
        backend_root = Path(__file__).resolve().parents[2]
        candidate = (backend_root / configured).resolve()
        if candidate.exists():
            return candidate
        project_root = backend_root.parent
        return (project_root / configured).resolve()

    def _build_model(self, architecture: str, num_classes: int, drop_rate: float) -> torch.nn.Module:
        return timm.create_model(
            architecture,
            pretrained=False,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

    def _load_checkpoint_model(self) -> None:
        checkpoint_path = self._checkpoint_path()
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f'Model checkpoint not found at {checkpoint_path}. Run training before starting inference.'
            )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.architecture = checkpoint.get('architecture', self.architecture)
        self.class_names = checkpoint.get('class_names', self.class_names)
        self.img_size = checkpoint.get('img_size', self.img_size)
        drop_rate = float(checkpoint.get('drop_rate', 0.2))

        self.model = self._build_model(
            architecture=self.architecture,
            num_classes=len(self.class_names),
            drop_rate=drop_rate,
        ).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()

        self._transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def load(self) -> None:
        with self._lock:
            if self.active_backend is not None:
                return

            errors: list[str] = []
            if self.backend_preference in {'auto', 'opencv_zoo'}:
                try:
                    self._load_opencv_model()
                    self.active_backend = 'opencv_zoo'
                    logger.info('Emotion model backend: OpenCV Zoo pretrained')
                    return
                except Exception as exc:
                    errors.append(f'OpenCV Zoo load failed: {exc}')
                    logger.warning('OpenCV Zoo FER load failed: %s', exc)
                    if self.backend_preference == 'opencv_zoo':
                        logger.warning('Falling back to checkpoint backend after pretrained model failure')

            if self.backend_preference in {'auto', 'checkpoint', 'opencv_zoo'}:
                self._load_checkpoint_model()
                self.active_backend = 'checkpoint'
                logger.info('Emotion model backend: local checkpoint')
                return

            raise ValueError(f'Unsupported EMOTION_MODEL_BACKEND: {self.backend_preference}. Errors: {errors}')

    def _tta_batch(self, rgb_face: np.ndarray) -> torch.Tensor:
        original = Image.fromarray(rgb_face.astype(np.uint8))
        flipped = original.transpose(Image.FLIP_LEFT_RIGHT)
        tensors = [self._transform(original), self._transform(flipped)]
        return torch.stack(tensors).to(self.device)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        stable = logits - np.max(logits)
        exp_logits = np.exp(stable)
        denom = float(np.sum(exp_logits))
        if denom <= 0:
            return np.ones_like(logits) / max(len(logits), 1)
        return exp_logits / denom

    def _opencv_preprocess(self, rgb_face: np.ndarray) -> np.ndarray:
        resized = cv2.resize(rgb_face, (112, 112), interpolation=cv2.INTER_AREA)
        image = resized.astype(np.float32, copy=False) / 255.0
        image = (image - 0.5) / 0.5
        return cv2.dnn.blobFromImage(image)

    def _opencv_forward(self, rgb_face: np.ndarray) -> np.ndarray:
        assert self.cv_model is not None
        input_blob = self._opencv_preprocess(rgb_face)
        self.cv_model.setInput(input_blob, self.cv_input_name)

        try:
            outputs = self.cv_model.forward(self.cv_output_names)
        except cv2.error as exc:
            logger.warning('OpenCV DNN forward failed; retrying with CPU backend: %s', exc)
            self.cv_model.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.cv_model.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            try:
                outputs = self.cv_model.forward(self.cv_output_names)
            except cv2.error:
                outputs = self.cv_model.forward()

        if isinstance(outputs, list):
            raw = np.asarray(outputs[0], dtype=np.float32)
        else:
            raw = np.asarray(outputs, dtype=np.float32)
        return raw.reshape(-1)

    def _project_probabilities(self, source_probs: np.ndarray) -> dict[str, float]:
        projected = {label: 0.0 for label in self.class_names}
        for label, score in zip(self.cv_source_labels, source_probs):
            mapped_label = self.cv_label_aliases.get(label, label)
            if mapped_label in projected:
                projected[mapped_label] += float(score)

        total = sum(projected.values())
        if total > 0:
            for key in projected:
                projected[key] /= total
        return projected

    def _predict_opencv(self, rgb_face: np.ndarray) -> tuple[str, float, dict[str, float]]:
        logits = self._opencv_forward(rgb_face)
        flipped_logits = self._opencv_forward(cv2.flip(rgb_face, 1))
        averaged_logits = (logits + flipped_logits) / 2.0

        probs = self._softmax(averaged_logits)
        prob_map = self._project_probabilities(probs)

        emotion = max(prob_map, key=prob_map.get)
        confidence = float(prob_map[emotion])
        return emotion, confidence, prob_map

    @torch.inference_mode()
    def _predict_checkpoint(self, rgb_face: np.ndarray) -> tuple[str, float, dict[str, float]]:
        assert self.model is not None
        tensor = self._tta_batch(rgb_face)

        with torch.autocast(device_type=self.device.type, enabled=self.device.type == 'cuda'):
            logits = self.model(tensor)
            avg_logits = logits.mean(dim=0, keepdim=True)
            probs = torch.softmax(avg_logits / self.temperature, dim=1).detach().cpu().numpy()[0]

        idx = int(np.argmax(probs))
        emotion = self.class_names[idx]
        confidence = float(probs[idx])
        prob_map = {label: float(score) for label, score in zip(self.class_names, probs)}
        return emotion, confidence, prob_map

    def predict(self, rgb_face: np.ndarray) -> tuple[str, float, dict[str, float]]:
        if self.active_backend is None:
            self.load()

        if self.active_backend == 'opencv_zoo':
            return self._predict_opencv(rgb_face)
        if self.active_backend == 'checkpoint':
            return self._predict_checkpoint(rgb_face)

        raise RuntimeError('Emotion model backend is not initialized')


emotion_model_service = EmotionModelService()
