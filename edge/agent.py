import argparse
import dataclasses
import json
import logging
import time
import uuid
import base64
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import requests
import yaml
import numpy as np

MODEL = None
CRNN_SESSION = None
MODEL_PATH = Path("weights/yolo_digits_best.pt")
CRNN_PATH = next(iter(Path("weights").glob("crnn*.onnx")), None)


log = logging.getLogger("edge.agent")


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
        path.write_text(yaml.safe_dump(data))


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


def capture_frame(camera_index: int) -> Optional[Any]:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        log.error("Could not open camera index %s", camera_index)
        return None
    ok, frame = cap.read()
    cap.release()
    if not ok:
        log.error("Failed to read frame from camera %s", camera_index)
        return None
    return frame


def load_model() -> Optional[Any]:
    global MODEL
    if MODEL is not None:
        return MODEL
    if MODEL_PATH.exists():
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dep
            log.warning("Ultralytics not available: %s; fallback to mean intensity", exc)
            return None
        try:
            MODEL = YOLO(str(MODEL_PATH))
            log.info("Loaded YOLO model from %s", MODEL_PATH)
        except Exception as exc:  # pragma: no cover
            log.warning("Failed to load model %s: %s; fallback to mean intensity", MODEL_PATH, exc)
            MODEL = None
    return MODEL


def load_crnn() -> Optional[Any]:
    global CRNN_SESSION
    if CRNN_SESSION is not None:
        return CRNN_SESSION
    if CRNN_PATH and CRNN_PATH.exists():
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:  # pragma: no cover
            log.warning("onnxruntime not available: %s", exc)
            return None
        try:
            CRNN_SESSION = ort.InferenceSession(str(CRNN_PATH))
            log.info("Loaded CRNN model from %s", CRNN_PATH)
        except Exception as exc:  # pragma: no cover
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
    target_h = 32
    target_w = 100
    try:
        inp_meta = sess.get_inputs()[0]
        shape = inp_meta.shape
        # shape like [1, 1, 64, 256] or [None, 1, 64, 256]
        if len(shape) >= 4:
            if isinstance(shape[2], int):
                target_h = shape[2]
            if isinstance(shape[3], int):
                target_w = shape[3]
    except Exception:
        pass
    new_w = max(1, int(w * target_h / h))
    resized = cv2.resize(gray, (new_w, target_h))
    target_w = max(target_w, new_w)
    pad = np.zeros((target_h, target_w), dtype=np.uint8)
    pad[:, :new_w] = resized
    norm = pad.astype(np.float32) / 255.0
    inp = norm[None, None, :, :]  # [1,1,H,W]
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


def run_inference(frame: Any) -> float:
    # Tiny or non-RGB frames: just return mean.
    if getattr(frame, "ndim", 0) < 3 or frame.shape[0] < 10 or frame.shape[1] < 10:
        try:
            return float(frame.mean())
        except Exception:
            return 0.0
    model = load_model()
    digits_value: Optional[float] = None
    crop_for_crnn = frame
    if model is not None:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = model.predict(source=rgb, verbose=False)
            if results:
                result = results[0]
                boxes = getattr(result, "boxes", None)
                if boxes is not None and len(boxes) > 0:
                    order = boxes.xywh[:, 0].argsort()
                    digits = []
                    xs = []
                    ys = []
                    xe = []
                    ye = []
                    for idx in order:
                        cls_id = int(boxes.cls[idx].item())
                        digits.append(str(cls_id))
                        x, y, w, h = boxes.xywh[idx].tolist()
                        xs.append(x - w / 2)
                        xe.append(x + w / 2)
                        ys.append(y - h / 2)
                        ye.append(y + h / 2)
                    reading_str = "".join(digits)
                    try:
                        digits_value = float(reading_str) if reading_str else None
                    except ValueError:
                        digits_value = None
                    # crop around digit boxes for CRNN
                    if xs and ys:
                        x0, y0 = max(int(min(xs)), 0), max(int(min(ys)), 0)
                        x1, y1 = min(int(max(xe)), frame.shape[1]), min(int(max(ye)), frame.shape[0])
                        crop_for_crnn = frame[y0:y1, x0:x1]
        except Exception as exc:  # pragma: no cover
            log.warning("YOLO inference failed: %s", exc)
    crnn_value = run_crnn(crop_for_crnn)
    if crnn_value is not None:
        return crnn_value
    if digits_value is not None:
        return digits_value
    return float(frame.mean())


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
    _, buf = cv2.imencode(".jpg", frame)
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

        cmd = {}
        try:
            cmd = fetch_commands(cfg)
        except RuntimeError as exc:
            if str(exc) == "TOKEN_INVALID":
                log.warning("Token invalid while fetching commands; attempting to re-pair")
                cfg.device_token = None
                cfg.device_id = None
                if cfg.pair_code or cfg.last_pair_code:
                    try:
                        cfg = pair_device(cfg, cfg_path)
                    except Exception as pair_exc:  # pragma: no cover
                        log.error("Re-pair failed: %s", pair_exc)
                        break
                else:
                    log.error("No pair_code available to re-pair")
                    break
        if cmd.get("capture_interval_s") and isinstance(cmd.get("capture_interval_s"), int):
            cfg.capture_interval_s = int(cmd["capture_interval_s"])

        frame = capture_frame(cfg.camera_index)
        if frame is not None:
            value = run_inference(frame)
            try:
                send_reading(cfg, value)
                if cmd.get("snapshot_request"):
                    try:
                        send_snapshot(cfg, frame, value)
                    except RuntimeError as exc:
                        if str(exc) == "TOKEN_INVALID":
                            log.warning("Token invalid during snapshot; attempting to re-pair")
                            cfg.device_token = None
                            cfg.device_id = None
                            if cfg.pair_code or cfg.last_pair_code:
                                cfg = pair_device(cfg, cfg_path)
                            else:
                                log.error("No pair_code available to re-pair")
                                break
                        else:
                            log.error("Error sending snapshot: %s", exc)
            except RuntimeError as exc:
                if str(exc) == "TOKEN_INVALID":
                    log.warning("Token invalid; attempting to re-pair")
                    cfg.device_token = None
                    cfg.device_id = None
                    if cfg.pair_code or cfg.last_pair_code:
                        try:
                            cfg = pair_device(cfg, cfg_path)
                        except Exception as pair_exc:  # pragma: no cover - best effort
                            log.error("Re-pair failed: %s", pair_exc)
                            break
                    else:
                        log.error("No pair_code available to re-pair")
                        break
                else:
                    log.error("Error sending reading: %s", exc)
        else:
            log.warning("Skipping send because frame capture failed")

        if args.once:
            break
        time.sleep(max(1, cfg.capture_interval_s))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
