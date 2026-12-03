"""CPU MiniFASNet inference using the documented BGR inputs and ONNX exports."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import Request, urlopen

import cv2
import numpy as np

from models import MODEL_DIR, sha256


MODELS = (
    ('MiniFASNetV2', 2.7, 'b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907'),
    ('MiniFASNetV1SE', 4.0, 'ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676'),
)
RELEASE = 'https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/'


def face_blob(frame, box, scale):
    x, y, width, height = (float(v) for v in box)
    image_h, image_w = frame.shape[:2]
    if min(width, height, image_h, image_w) <= 1:
        raise ValueError('invalid_face_crop')
    scale = min(scale, (image_w-1)/width, (image_h-1)/height)
    center_x, center_y = x+width/2, y+height/2
    half_w, half_h = width*scale/2, height*scale/2
    left = int(np.clip(center_x-half_w, 0, image_w-1))
    top = int(np.clip(center_y-half_h, 0, image_h-1))
    left = min(left, image_w-1-int(half_w*2))
    top = min(top, image_h-1-int(half_h*2))
    crop = frame[top:top+int(half_h*2)+1, left:left+int(half_w*2)+1]
    return cv2.dnn.blobFromImage(crop, size=(80, 80))


class MiniFASNet:
    def __init__(self, directory=MODEL_DIR):
        self.directory = Path(directory)
        self.nets = {}
        self.errors = {}
        self.prepare_ms = {}

    def _load(self, name, digest, download, progress):
        path = self.directory / (name + '.onnx')
        if not path.is_file() or sha256(path) != digest:
            if not download:
                raise ValueError('model_file_missing_or_invalid')
            progress(f'{name} 모델 준비 중…')
            self.directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.directory, suffix='.part', delete=False) as partial:
                temporary = Path(partial.name)
            try:
                request = Request(RELEASE + path.name, headers={'User-Agent': 'LocalFaceDemo/1.0'})
                with urlopen(request, timeout=8) as response:
                    data = response.read(2_000_001)
                if len(data) > 2_000_000:
                    raise ValueError('model_download_too_large')
                temporary.write_bytes(data)
                if sha256(temporary) != digest:
                    raise ValueError('model_checksum_mismatch')
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        net = cv2.dnn.readNetFromONNX(np.frombuffer(path.read_bytes(), dtype=np.uint8))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.nets[name] = net

    def prepare(self, ensemble, progress=lambda _: None, *, download=False):
        for name, _, digest in MODELS[:2 if ensemble else 1]:
            if name in self.nets or (name in self.errors and not download):
                continue
            started = perf_counter()
            try:
                self._load(name, digest, download, progress)
                self.errors.pop(name, None)
            except (OSError, ValueError, cv2.error) as exc:
                self.errors[name] = type(exc).__name__ + ': ' + str(exc).splitlines()[0][:160]
                progress(f'{name} 준비 실패 · 해당 검사는 판정 불가로 기록됩니다.')
            self.prepare_ms[name] = round((perf_counter()-started)*1000, 2)

    def predict(self, blobs):
        outputs = {}
        for name, blob in blobs.items():
            started = perf_counter()
            probabilities, reason = None, self.errors.get(name)
            if name in self.nets:
                try:
                    net = self.nets[name]
                    net.setInput(blob)
                    logits = np.asarray(net.forward()).reshape(-1).astype(float)
                    if logits.size != 3 or not np.isfinite(logits).all():
                        raise ValueError('invalid_model_output')
                    weights = np.exp(logits-logits.max())
                    probabilities = (weights/weights.sum()).tolist()
                    reason = None
                except (ValueError, cv2.error) as exc:
                    reason = type(exc).__name__ + ': ' + str(exc).splitlines()[0][:160]
            outputs[name] = dict(probabilities=probabilities, reason=reason or (None if probabilities else 'model_unavailable'),
                                 processing_ms=round((perf_counter()-started)*1000, 2))
        return outputs
