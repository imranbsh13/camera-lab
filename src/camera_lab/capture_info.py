import argparse
import time

import cv2

from camera_lab.timing import frame_stats


def main() -> None:
    p = argparse.ArgumentParser(description="Measure what a camera really delivers")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30)
    p.add_argument(
        "--fourcc", default="", help="e.g. MJPG or YUY2; empty = camera default"
    )
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--warmup", type=int, default=30)
    args = p.parse_args()

    cap = cv2.VideoCapture(args.device, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera device: {args.device}")

    timestamps: list[float] = []
    last_frame_shape: tuple[int, ...] | None = None
    try:
        # Pixel format must be set AFTER width/height with DirectShow

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        if args.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*args.fourcc))

        reported_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        reported_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        reported_fps = cap.get(cv2.CAP_PROP_FPS)

        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        reported_fourcc = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4))

        for _ in range(args.warmup):
            ok, _frame = cap.read()
            if not ok:
                raise SystemExit("Failed to read warm-up frame")

        start_time = time.perf_counter()
        while time.perf_counter() - start_time < args.seconds:
            ok, frame = cap.read()
            timestamp = time.perf_counter()
            if not ok:
                raise SystemExit("Failed to read a camera frame")
            timestamps.append(timestamp)
            last_frame_shape = frame.shape
    finally:
        cap.release()

    if last_frame_shape is None or len(timestamps) < 2:
        raise SystemExit("Not enough frames to calculate timing")

    stats = frame_stats(timestamps)
    actual_height, actual_width = last_frame_shape[:2]
    fourcc = args.fourcc or "default"

    print(f"Format:    requested {fourcc}, reported {reported_fourcc}")
    print(f"Requested: {args.width}x{args.height} @ {args.fps:.2f} FPS")
    print(
        f"Reported:  {reported_width:.0f}x{reported_height:.0f} "
        f"@ {reported_fps:.2f} FPS"
    )
    print(f"Actual:    {actual_width}x{actual_height}")
    print(f"Frames:    {stats.n_frames}")
    print(f"Measured:  {stats.fps:.2f} FPS")
    print(
        f"Interval:  mean {stats.mean_interval_ms:.2f} ms, "
        f"jitter {stats.jitter_ms:.2f} ms, max {stats.max_interval_ms:.2f} ms"
    )


if __name__ == "__main__":
    main()
