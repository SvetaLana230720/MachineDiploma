import argparse
import dataclasses
import logging
import time
import uuid
import base64
import re

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import requests
import yaml
import numpy as np

MODEL = None
CRNN_SESSION = None
OCR_READER = None

MODEL_PATH = Path("weights/yolo_digits_best.pt")
CRNN_PATH = next(iter(Path("weights").glob("crnn*.onnx")), None)

log = logging.getLogger("edge.agent")


# ---------------------------- CONFIG ----------------------------

@dataclasses.dataclass
class Config:
    gateway_url: str
    pair_code: Optional[str]
    last_pair_code: Optional[str]
    device_token: Optional[str]
    device_id: Optional[str]
    capture_interval_s: int = 30
    camera_index: int = 0
    hw_uid: Optional[str] = None
    friendly_name: Optional[str] = None

    @classmethod
    def load(cls, path: Path) -> "Config":
        data = yaml.safe_load(path.read_text()) or {}
        pair_code = data.get("pair_code")
        return cls(
            gateway_url=data["gateway_url"],
            pair_code=pair_code,
            last_pair_code=data.get("last_pair_code") or pair_code,
            device_token=data.get("device_token"),
            device_id=data.get("device_id"),
            capture_interval_s=int(data.get("capture_interval_s", 30)),
            camera_index=int(data.get("camera_index", 0)),
            hw_uid=data.get("hw_uid"),
            friendly_name=data.get("friendly_name"),
        )

    def save(self, path: Path) -> None:
        data: Dict[str, Any] = dataclasses.asdict(self)
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


# ---------------------------- PAIRING ----------------------------

def pair_device(cfg: Config, cfg_path: Path) -> Config:
    code = cfg.pair_code or cfg.last_pair_code
    if not code:
        raise RuntimeError("pair_code is missing in config; create a code via gateway/bot first")

    hw_uid = cfg.hw_uid or hex(uuid.getnode())
    payload = {"pair_code": code, "hw_uid": hw_uid, "friendly_name": cfg.friendly_name}
    url = f"{cfg.gateway_url.rstrip('/')}/api/devices/pair"
    log.info("Pairing device via %s", url)

    resp = requests.post(url, json=payload, timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(f"Pairing failed: {resp.status_code} {resp.text}")

    data = resp.json()
    cfg.device_id = data["device_id"]
    cfg.device_token = data["device_token"]
    cfg.hw_uid = hw_uid
    cfg.pair_code = code
    cfg.last_pair_code = code
    cfg.save(cfg_path)

    log.info("Paired device_id=%s", cfg.device_id)
    return cfg


# ---------------------------- CAMERA ----------------------------

def capture_frame(camera_index: int) -> Optional[Any]:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        log.error("Could not open camera index %s", camera_index)
        return None

    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        log.error("Failed to read frame from camera %s", camera_index)
        return None
    return frame


# ---------------------------- YOLO ----------------------------

def load_model() -> Optional[Any]:
    global MODEL
    if MODEL is not None:
        return MODEL

    if not MODEL_PATH.exists():
        log.warning("YOLO weights not found: %s", MODEL_PATH)
        return None

    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:
        log.warning("Ultralytics not available: %s", exc)
        return None

    try:
        MODEL = YOLO(str(MODEL_PATH))
        log.info("Loaded YOLO model from %s", MODEL_PATH)
    except Exception as exc:
        log.warning("Failed to load model %s: %s", MODEL_PATH, exc)
        MODEL = None

    return MODEL


def _clip_box(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x0 = max(0, min(x0, w - 1))
    y0 = max(0, min(y0, h - 1))
    x1 = max(0, min(x1, w))
    y1 = max(0, min(y1, h))
    if x1 <= x0:
        x1 = min(w, x0 + 1)
    if y1 <= y0:
        y1 = min(h, y0 + 1)
    return x0, y0, x1, y1


def yolo_get_roi_and_digits(frame_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[float]]:
    """
    Возвращает (crop_for_ocr/crnn, digits_value если есть).
    Поддерживает 2 варианта:
      1) YOLO детектит окно целиком (обычно 1 класс "window") -> берём лучший bbox как ROI
      2) YOLO детектит каждую цифру как класс 0..9 -> сортируем по X и склеиваем
    """
    model = load_model()
    if model is None:
        return frame_bgr, None

    H, W = frame_bgr.shape[:2]

    try:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = model.predict(source=rgb, verbose=False)
    except Exception as exc:
        log.warning("YOLO inference failed: %s", exc)
        return frame_bgr, None

    if not results:
        return frame_bgr, None

    r = results[0]
    boxes = getattr(r, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return frame_bgr, None

    # Соберём numpy
    try:
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
    except Exception:
        return frame_bgr, None

    # Эвристика: если классов мало и боксов мало — это "окно"
    unique_cls = set(cls.tolist())
    looks_like_window_detector = (len(unique_cls) <= 2) and (len(xyxy) <= 3)

    if looks_like_window_detector:
        best_i = int(np.argmax(conf))
        x0, y0, x1, y1 = xyxy[best_i].astype(int).tolist()

        # небольшой padding вокруг окна
        pad_x = int(0.08 * (x1 - x0))
        pad_y = int(0.12 * (y1 - y0))
        x0, y0, x1, y1 = _clip_box(x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y, W, H)

        crop = frame_bgr[y0:y1, x0:x1].copy()
        log.info("YOLO ROI conf=%.2f x=%d:%d y=%d:%d", float(conf[best_i]), x0, x1, y0, y1)
        return crop, None

    # Иначе считаем, что это детектор цифр (классы 0..9)
    try:
        # сортировка по центру X
        centers_x = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        order = np.argsort(centers_x)

        digits = [str(int(cls[i])) for i in order]
        reading_str = "".join(digits)
        digits_value: Optional[float]
        try:
            digits_value = float(reading_str) if reading_str else None
        except ValueError:
            digits_value = None

        # ROI = объединение всех digit-боксов
        x0 = int(np.min(xyxy[order, 0]))
        y0 = int(np.min(xyxy[order, 1]))
        x1 = int(np.max(xyxy[order, 2]))
        y1 = int(np.max(xyxy[order, 3]))

        pad_x = int(0.15 * (x1 - x0))
        pad_y = int(0.25 * (y1 - y0))
        x0, y0, x1, y1 = _clip_box(x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y, W, H)
        crop = frame_bgr[y0:y1, x0:x1].copy()

        log.info("YOLO digits='%s' ROI x=%d:%d y=%d:%d", reading_str, x0, x1, y0, y1)
        return crop, digits_value
    except Exception as exc:
        log.warning("YOLO digit parse failed: %s", exc)
        return frame_bgr, None


# ---------------------------- EASYOCR ----------------------------

def load_ocr():
    global OCR_READER
    if OCR_READER is not None:
        return OCR_READER

    try:
        import easyocr  # type: ignore
    except Exception as exc:
        log.warning("easyocr not available: %s", exc)
        return None

    try:
        OCR_READER = easyocr.Reader(["en"], gpu=False)
        log.info("Loaded EasyOCR")
    except Exception as exc:
        log.warning("Failed to init EasyOCR: %s", exc)
        OCR_READER = None

    return OCR_READER


def run_easyocr(crop_bgr: np.ndarray) -> Optional[str]:
    reader = load_ocr()
    if reader is None:
        return None

    if crop_bgr is None or crop_bgr.size == 0:
        return None

    try:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    except Exception:
        gray = crop_bgr

    # мягкая нормализация контраста
    try:
        gray = cv2.equalizeHist(gray)
    except Exception:
        pass

    # иногда помогает увеличить в 2 раза
    try:
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    except Exception:
        pass

    try:
        texts = reader.readtext(
            gray,
            detail=0,
            allowlist="0123456789",
            paragraph=False,
        )
    except Exception as exc:
        log.warning("EasyOCR failed: %s", exc)
        return None

    if not texts:
        return None

    joined = "".join(texts)
    digits = re.sub(r"\D+", "", joined)
    if not digits:
        return None
    return digits


# ---------------------------- CRNN (optional fallback) ----------------------------

def load_crnn() -> Optional[Any]:
    global CRNN_SESSION
    if CRNN_SESSION is not None:
        return CRNN_SESSION
    if CRNN_PATH and CRNN_PATH.exists():
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:
            log.warning("onnxruntime not available: %s", exc)
            return None
        try:
            CRNN_SESSION = ort.InferenceSession(str(CRNN_PATH))
            log.info("Loaded CRNN model from %s", CRNN_PATH)
        except Exception as exc:
            log.warning("Failed to load CRNN %s: %s", CRNN_PATH, exc)
            CRNN_SESSION = None
    return CRNN_SESSION


def decode_crnn_logits(logits: np.ndarray) -> Optional[str]:
    # logits shape [1, seq, classes] or [seq, classes]
    if logits.ndim == 3:
        logits = logits[0]
    blank = logits.shape[1] - 1
    best = logits.argmax(axis=1)
    chars = []
    prev = None
    for b in best:
        if b == blank or b == prev:
            prev = b
            continue
        chars.append(str(int(b)))
        prev = b
    return "".join(chars) if chars else None


def run_crnn(crop: np.ndarray) -> Optional[float]:
    sess = load_crnn()
    if sess is None:
        return None

    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    except Exception:
        gray = crop

    h, w = gray.shape[:2]
    target_h = 64
    target_w = 256

    # читаем shape из onnx, если фиксированный
    try:
        inp_meta = sess.get_inputs()[0]
        shape = inp_meta.shape  # [1,1,H,W] или [None,1,H,W]
        if len(shape) >= 4:
            if isinstance(shape[2], int):
                target_h = shape[2]
            if isinstance(shape[3], int):
                target_w = shape[3]
    except Exception:
        pass

    if h <= 0 or w <= 0:
        return None

    # строгий resize в target_w/target_h (без авто-паддинга)
    try:
        resized = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    except Exception as exc:
        log.warning("CRNN resize failed: %s", exc)
        return None

    x = resized.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    inp = x[None, None, :, :]  # [1,1,H,W]

    try:
        input_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {input_name: inp})
    except Exception as exc:
        log.warning("CRNN inference failed: %s", exc)
        return None

    if not outputs:
        return None

    text = decode_crnn_logits(outputs[0])
    if text:
        try:
            return float(text)
        except ValueError:
            return None
    return None


# ---------------------------- PIPELINE ----------------------------

def run_inference(frame: Any) -> float:
    if getattr(frame, "ndim", 0) < 3 or frame.shape[0] < 10 or frame.shape[1] < 10:
        try:
            return float(frame.mean())
        except Exception:
            return 0.0

    crop_for_text, digits_value = yolo_get_roi_and_digits(frame)

    # 1) EasyOCR на ROI
    ocr_text = run_easyocr(crop_for_text)
    if ocr_text:
        log.info("EasyOCR text: '%s'", ocr_text)
        try:
            return float(ocr_text)
        except ValueError:
            pass

    # 2) CRNN fallback (если оставляешь)
    crnn_value = run_crnn(crop_for_text)
    if crnn_value is not None:
        return crnn_value

    # 3) если YOLO был digit-detector и собрал строку
    if digits_value is not None:
        return digits_value

    return float(frame.mean())


# ---------------------------- GATEWAY API ----------------------------

def send_reading(cfg: Config, value: float, image_url: Optional[str] = None) -> None:
    if not cfg.device_token or not cfg.device_id:
        raise RuntimeError("Device not paired; missing token or id")

    url = f"{cfg.gateway_url.rstrip('/')}/api/readings"
    payload = {
        "device_id": cfg.device_id,
        "value": value,
        "image_url": image_url,
        "timestamp": int(time.time()),
    }
    headers = {"Authorization": f"Bearer {cfg.device_token}"}

    resp = requests.post(url, json=payload, headers=headers, timeout=10)
    if resp.status_code == 401:
        raise RuntimeError("TOKEN_INVALID")
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to send reading: {resp.status_code} {resp.text}")

    log.info("Sent reading %.2f for device %s", value, cfg.device_id)


def send_snapshot(cfg: Config, frame: Any, value: Optional[float] = None) -> None:
    if not cfg.device_token or not cfg.device_id:
        raise RuntimeError("Device not paired; missing token or id")

    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Failed to encode snapshot")

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    url = f"{cfg.gateway_url.rstrip('/')}/api/devices/{cfg.device_id}/snapshot"
    payload = {"value": value, "timestamp": int(time.time()), "image_b64": b64}
    headers = {"Authorization": f"Bearer {cfg.device_token}"}

    resp = requests.post(url, json=payload, headers=headers, timeout=10)
    if resp.status_code == 401:
        raise RuntimeError("TOKEN_INVALID")
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to send snapshot: {resp.status_code} {resp.text}")

    log.info("Sent snapshot for device %s", cfg.device_id)


def fetch_commands(cfg: Config) -> Dict[str, Any]:
    if not cfg.device_token or not cfg.device_id:
        return {}

    url = f"{cfg.gateway_url.rstrip('/')}/api/devices/{cfg.device_id}/commands"
    headers = {"Authorization": f"Bearer {cfg.device_token}"}

    resp = requests.get(url, headers=headers, timeout=10)
    if resp.status_code == 401:
        raise RuntimeError("TOKEN_INVALID")
    if resp.status_code != 200:
        log.warning("Failed to fetch commands: %s %s", resp.status_code, resp.text)
        return {}
    return resp.json()


# ---------------------------- MAIN LOOP ----------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Edge agent for meter reading.")
    parser.add_argument("--config", type=Path, default=Path("edge/config.yaml"), help="Path to config YAML.")
    parser.add_argument("--once", action="store_true", help="Run single capture instead of loop.")
    parser.add_argument("--pair-code", type=str, help="Override pair code (will persist to config).")
    parser.add_argument("--gateway-url", type=str, help="Override gateway URL (will persist to config).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg_path: Path = args.config
    if not cfg_path.exists():
        raise SystemExit(f"Config not found at {cfg_path}")

    cfg = Config.load(cfg_path)

    if args.pair_code:
        cfg.pair_code = args.pair_code
        cfg.last_pair_code = args.pair_code
        cfg.device_token = None
        cfg.device_id = None
        cfg.save(cfg_path)
        log.info("Pair code overridden from CLI: %s", args.pair_code)

    if args.gateway_url:
        cfg.gateway_url = args.gateway_url
        cfg.save(cfg_path)
        log.info("Gateway URL overridden from CLI: %s", args.gateway_url)

    while True:
        if not cfg.device_token or not cfg.device_id:
            try:
                cfg = pair_device(cfg, cfg_path)
            except Exception as exc:
                log.warning("Pairing failed: %s; will retry", exc)
                time.sleep(5)
                continue

        cmd: Dict[str, Any] = {}
        try:
            cmd = fetch_commands(cfg)
        except RuntimeError as exc:
            if str(exc) == "TOKEN_INVALID":
                log.warning("Token invalid while fetching commands; attempting to re-pair")
                cfg.device_token = None
                cfg.device_id = None
                time.sleep(1)
                continue
            else:
                log.warning("Command fetch error: %s", exc)

        if isinstance(cmd.get("capture_interval_s"), int):
            cfg.capture_interval_s = int(cmd["capture_interval_s"])

        frame = capture_frame(cfg.camera_index)
        if frame is not None:
            value = run_inference(frame)
            try:
                send_reading(cfg, value)
                if cmd.get("snapshot_request"):
                    send_snapshot(cfg, frame, value)
            except RuntimeError as exc:
                if str(exc) == "TOKEN_INVALID":
                    log.warning("Token invalid; will re-pair next loop")
                    cfg.device_token = None
                    cfg.device_id = None
                else:
                    log.error("Send error: %s", exc)
        else:
            log.warning("Skipping send because frame capture failed")

        if args.once:
            break

        time.sleep(max(1, int(cfg.capture_interval_s)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
