import argparse
import dataclasses
import logging
import time
import uuid
import base64
import re

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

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

# OCR ROI canonical size (как в Colab)
ROI_H, ROI_W = 64, 256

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

    try:
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
    except Exception:
        return frame_bgr, None

    unique_cls = set(cls.tolist())
    looks_like_window_detector = (len(unique_cls) <= 2) and (len(xyxy) <= 3)

    if looks_like_window_detector:
        best_i = int(np.argmax(conf))
        x0, y0, x1, y1 = xyxy[best_i].astype(int).tolist()

        pad_x = int(0.08 * (x1 - x0))
        pad_y = int(0.12 * (y1 - y0))
        x0, y0, x1, y1 = _clip_box(x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y, W, H)

        crop = frame_bgr[y0:y1, x0:x1].copy()
        log.info("YOLO ROI conf=%.2f x=%d:%d y=%d:%d", float(conf[best_i]), x0, x1, y0, y1)
        return crop, None

    # digit-detector mode (classes 0..9)
    try:
        centers_x = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        order = np.argsort(centers_x)

        digits = [str(int(cls[i])) for i in order]
        reading_str = "".join(digits)
        digits_value: Optional[float]
        try:
            digits_value = float(reading_str) if reading_str else None
        except ValueError:
            digits_value = None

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


# ---------------------------- EASYOCR (ROBUST) ----------------------------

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


def _resize_keep_aspect_gray(img_gray: np.ndarray, target_h=ROI_H, target_w=ROI_W) -> np.ndarray:
    h, w = img_gray.shape[:2]
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img_gray, (nw, nh), interpolation=cv2.INTER_CUBIC)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def preprocess_variants_for_ocr(roi_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    base = _resize_keep_aspect_gray(gray)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(base)

    blur = cv2.GaussianBlur(base, (0, 0), 1.0)
    sharp = cv2.addWeighted(base, 1.6, blur, -0.6, 0)

    _, otsu = cv2.threshold(base, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    adap = cv2.adaptiveThreshold(
        base, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 7
    )

    kernel = np.ones((2, 2), np.uint8)
    morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel, iterations=1)

    return {
        "base": base,
        "clahe": clahe,
        "sharp": sharp,
        "otsu": otsu,
        "adaptive": adap,
        "morph": morph,
    }


def best_6_digits_from_text(digits: str) -> Optional[str]:
    if len(digits) == 6:
        return digits
    if len(digits) < 6:
        return None

    cands = [digits[i:i + 6] for i in range(0, len(digits) - 5)]

    def score(s: str):
        leading_zeros = len(s) - len(s.lstrip("0"))
        return (leading_zeros, -int(s) if s.isdigit() else 0)

    cands.sort(key=score, reverse=True)
    return cands[0] if cands else None


def ocr_split_6_on_morph(reader, roi_bgr: np.ndarray, decoder: str = "beamsearch") -> Tuple[Optional[str], float, float, List[str], List[float]]:
    """
    Самый устойчивый режим:
      morph -> срез верха -> 6 сегментов -> OCR по одной цифре
    """
    variants = preprocess_variants_for_ocr(roi_bgr)
    img = variants["morph"]

    # убрать верхние 20% (надписи/блики)
    h, w = img.shape[:2]
    img = img[int(0.2 * h):, :]

    h, w = img.shape[:2]
    step = w // 6

    per_digit: List[str] = []
    per_conf: List[float] = []

    for i in range(6):
        x1 = i * step
        x2 = (i + 1) * step if i < 5 else w
        d = img[:, x1:x2]
        d = cv2.copyMakeBorder(d, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)

        out = reader.readtext(
            d,
            allowlist="0123456789",
            detail=1,
            paragraph=False,
            decoder=decoder,
        )

        if not out:
            per_digit.append("?")
            per_conf.append(0.0)
            continue

        best = max(out, key=lambda r: r[2])
        txt = re.sub(r"\D+", "", best[1] or "")
        per_digit.append(txt[0] if txt else "?")
        per_conf.append(float(best[2]))

    pred = "".join(per_digit)
    mean_conf = float(np.mean(per_conf)) if per_conf else 0.0
    min_conf = float(np.min(per_conf)) if per_conf else 0.0

    # доверяем split только если все цифры уверенные
    if "?" in pred or min_conf < 0.45:
        return None, mean_conf, min_conf, per_digit, per_conf

    return pred, mean_conf, min_conf, per_digit, per_conf


def run_easyocr(crop_bgr: np.ndarray) -> Optional[str]:
    """
    1) Пробуем самый устойчивый режим (split6 по morph) с фильтром уверенности
    2) Если не получилось — fallback: несколько препроцессингов + выбор лучшего 6-значного окна
    """
    reader = load_ocr()
    if reader is None:
        return None

    if crop_bgr is None or crop_bgr.size == 0:
        return None

    # 1) split6
    try:
        pred, mean_c, min_c, per_digit, per_conf = ocr_split_6_on_morph(reader, crop_bgr, decoder="beamsearch")
        if pred:
            log.info(
                "EasyOCR split6: pred='%s' mean=%.3f min=%.3f per=%s",
                pred, mean_c, min_c, list(zip(per_digit, [round(x, 3) for x in per_conf]))
            )
            return pred
    except Exception as exc:
        log.warning("EasyOCR split6 failed: %s", exc)

    # 2) vote fallback
    try:
        variants = preprocess_variants_for_ocr(crop_bgr)
    except Exception:
        try:
            variants = {"base": cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)}
        except Exception:
            variants = {"base": crop_bgr}

    best = None
    best_score = -1.0

    for name, img_gray in variants.items():
        try:
            out = reader.readtext(
                img_gray,
                detail=1,
                allowlist="0123456789",
                paragraph=False,
                decoder="beamsearch",
            )
        except Exception:
            continue

        if not out:
            continue

        out_sorted = sorted(out, key=lambda r: np.mean([p[0] for p in r[0]]))
        text_join = "".join([r[1] for r in out_sorted])
        conf_mean = float(np.mean([r[2] for r in out_sorted])) if out_sorted else 0.0

        digits = re.sub(r"\D+", "", text_join)
        six = best_6_digits_from_text(digits)
        if not six:
            continue

        leading_zeros = len(six) - len(six.lstrip("0"))
        score = conf_mean * (1.0 + 0.20 * leading_zeros)

        if score > best_score:
            best_score = score
            best = six

    if best:
        log.info("EasyOCR vote: pred='%s' score=%.3f", best, best_score)
        return best

    return None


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

    try:
        inp_meta = sess.get_inputs()[0]
        shape = inp_meta.shape
        if len(shape) >= 4:
            if isinstance(shape[2], int):
                target_h = shape[2]
            if isinstance(shape[3], int):
                target_w = shape[3]
    except Exception:
        pass

    if h <= 0 or w <= 0:
        return None

    try:
        resized = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    except Exception as exc:
        log.warning("CRNN resize failed: %s", exc)
        return None

    x = resized.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    inp = x[None, None, :, :]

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


# ---------------------------- VISUAL OVERLAY ----------------------------

def overlay_result(frame_bgr: np.ndarray, pred_text: str) -> np.ndarray:
    vis = frame_bgr.copy()
    cv2.putText(
        vis,
        f"pred: {pred_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return vis


# ---------------------------- PIPELINE ----------------------------

def run_inference(frame: Any) -> Tuple[float, str]:
    if getattr(frame, "ndim", 0) < 3 or frame.shape[0] < 10 or frame.shape[1] < 10:
        try:
            v = float(frame.mean())
        except Exception:
            v = 0.0
        return v, "N/A"

    crop_for_text, digits_value = yolo_get_roi_and_digits(frame)

    # 1) EasyOCR на ROI
    ocr_text = run_easyocr(crop_for_text)
    if ocr_text:
        log.info("EasyOCR text: '%s'", ocr_text)
        try:
            return float(ocr_text), ocr_text
        except ValueError:
            pass

    # 2) CRNN fallback
    crnn_value = run_crnn(crop_for_text)
    if crnn_value is not None:
        # возвращаем и текст, чтобы на snapshot было видно
        try:
            text = str(int(crnn_value)) if float(crnn_value).is_integer() else str(crnn_value)
        except Exception:
            text = str(crnn_value)
        return float(crnn_value), text

    # 3) если YOLO был digit-detector и собрал строку
    if digits_value is not None:
        try:
            text = str(int(digits_value)) if float(digits_value).is_integer() else str(digits_value)
        except Exception:
            text = str(digits_value)
        return float(digits_value), text

    v = float(frame.mean())
    return v, "N/A"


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
            value, text = run_inference(frame)
            frame_vis = overlay_result(frame, text)

            try:
                send_reading(cfg, value)
                if cmd.get("snapshot_request"):
                    # отправляем картинку уже с наложенным pred
                    send_snapshot(cfg, frame_vis, value)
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
