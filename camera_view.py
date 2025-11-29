import argparse
import sys

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description="Open webcam stream and display frames.")
    parser.add_argument("--device", type=int, default=0, help="Camera index (default 0).")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        sys.stderr.write(f"Could not open camera {args.device}\n")
        return 1

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            sys.stderr.write("Failed to read frame\n")
            break

        cv2.imshow("Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
