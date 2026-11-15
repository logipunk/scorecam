#!/usr/bin/env python3
"""Aim-trainer camera check, run on the trainer Pi (Zero 2 W + OV9281).

For each sensor mode and frame rate it answers:
  * how many frames per second really reach Python, and how many the sensor
    produced that we never saw (missed),
  * how long finding the aiming black takes per frame,
  * how steady the measured disk centre is with the camera standing still
    (the noise floor of the aim trace).

    python3 aim_fps_test.py                 # all modes, 5 s each
    python3 aim_fps_test.py --save 300      # also keep 300 raw frames per mode in ~/aim_clips/

Needs Picamera2 and OpenCV (apt: python3-picamera2 python3-opencv). The disk
finder here is a simple stand-in for timing, not the final tracker.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2

DISK_MM = 59.5  # ISSF 10 m air pistol aiming black
MODES = [((640, 400), 120), ((640, 400), 240), ((640, 400), 300),
         ((1280, 800), 60), ((1280, 800), 120), ((1280, 800), 143)]


def find_disk(gray: np.ndarray):
    """Search the whole frame for a dark round blob on bright paper.
    Returns (cx, cy, diameter) in pixels, or None."""
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    level, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, cen = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 40 or not 0.8 < w / h < 1.25 or not 0.68 < area / (w * h) < 0.88:
            continue
        # the blob must sit on bright paper: look at a frame 1.5x its size
        x0, y0, x1, y1 = max(x - w // 4, 0), max(y - h // 4, 0), x + w + w // 4, y + h + h // 4
        box = blur[y0:y1, x0:x1]
        border = np.concatenate([box[0], box[-1], box[:, 0], box[:, -1]])
        if np.median(border) <= level:
            continue
        if best is None or area > best[3]:
            best = (cen[i][0] * 2, cen[i][1] * 2, (w + h), area)
    return best[:3] if best else None


def track(gray: np.ndarray, cx: float, cy: float, d: float):
    """Refine the disk centre in a window around the last position.
    Returns (cx, cy, diameter, paper_level, black_level) or None if lost."""
    r = int(d)
    x0, y0 = int(cx) - r, int(cy) - r
    if x0 < 0 or y0 < 0 or x0 + 2 * r > gray.shape[1] or y0 + 2 * r > gray.shape[0]:
        return None
    roi = gray[y0:y0 + 2 * r, x0:x0 + 2 * r]
    lo, hi = np.percentile(roi, (3, 90))
    if hi - lo < 30:
        return None
    mask = (roi < (lo + hi) / 2).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y, w, h, area = stats[i]
    if not 0.75 < w / h < 1.33 or area < 0.4 * w * h:
        return None
    # grey-weighted centroid over the blob and a 2 px margin: sub-pixel, edge pixels count partly
    xa, ya, xb, yb = max(x - 2, 0), max(y - 2, 0), x + w + 2, y + h + 2
    wgt = np.clip((hi - roi[ya:yb, xa:xb].astype(np.float32)) / (hi - lo), 0, 1)
    m = cv2.moments(wgt)
    if m["m00"] <= 0:
        return None
    return (x0 + xa + m["m10"] / m["m00"], y0 + ya + m["m01"] / m["m00"], (w + h) / 2, float(hi), float(lo))


def cpu_busy():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:8]]
    return sum(v) - v[3] - v[4], sum(v)


def run_mode(cam: Picamera2, size, fps: int, seconds: float, save: int, out_dir: Path):
    period = int(round(1e6 / fps))
    cfg = cam.create_video_configuration(
        main={"size": (320, 200), "format": "YUV420"},
        raw={"size": size, "format": "R8"},
        sensor={"output_size": size, "bit_depth": 8},
        buffer_count=8,
        controls={"FrameDurationLimits": (period, period)})
    cam.configure(cfg)
    cam.start()
    time.sleep(1.5)  # let auto exposure settle
    w, h = size
    stamps, proc, pos, frames = [], [], [], []
    lock, levels, meta = None, (0.0, 0.0), {}
    busy0, total0 = cpu_busy()
    own0 = time.process_time()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        req = cam.capture_request()
        try:
            meta = req.get_metadata()
            stamps.append(meta["SensorTimestamp"])
            raw = req.make_array("raw")[:h, :w]
            p0 = time.perf_counter()
            if lock is None:
                lock = find_disk(raw)
            if lock is not None:
                res = track(raw, *lock)
                if res is None:
                    lock = None
                else:
                    lock, levels = res[:3], res[3:]
                    pos.append(res[:2])
            proc.append(time.perf_counter() - p0)
            if len(frames) < save:
                frames.append(raw.copy())
        finally:
            req.release()
    elapsed = time.monotonic() - t0
    own = time.process_time() - own0
    busy1, total1 = cpu_busy()
    cam.stop()

    dt = np.diff(np.array(stamps, dtype=np.int64)) / 1e3  # us between frames we received
    # shortest common gap = the sensor's real frame period (longer gaps are frames we missed)
    sensor_period = float(np.percentile(dt, 5)) if len(dt) else float("nan")
    missed = int(np.sum(np.round(dt / sensor_period) - 1)) if len(dt) else 0
    proc_ms = np.array(proc) * 1e3
    row = {
        "mode": f"{w}x{h}", "asked": fps, "sensor_fps": 1e6 / sensor_period,
        "got_fps": len(stamps) / elapsed, "missed_pct": 100 * missed / max(len(stamps) + missed, 1),
        "proc_med": float(np.median(proc_ms)), "proc_p99": float(np.percentile(proc_ms, 99)),
        "cpu_all": 100 * (busy1 - busy0) / max(total1 - total0, 1) * 4, "cpu_own": 100 * own / elapsed,
        "exp_us": meta.get("ExposureTime", 0), "gain": meta.get("AnalogueGain", 0),
        "paper": levels[0], "black": levels[1], "tracked": len(pos), "frames": len(stamps),
    }
    if len(pos) > 20:
        p = np.array(pos)
        row["disk_px"] = lock[2] if lock else float("nan")
        row["noise_px"] = float(np.hypot(p[:, 0].std(), p[:, 1].std()))
        row["centre"] = (float(p[:, 0].mean()), float(p[:, 1].mean()))
    if frames:
        out_dir.mkdir(exist_ok=True)
        path = out_dir / f"{w}x{h}_{fps}fps.npz"
        np.savez(path, frames=np.stack(frames), stamps_ns=np.array(stamps[:len(frames)]))
        row["saved"] = str(path)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--save", type=int, default=0, help="raw frames to keep per mode")
    ap.add_argument("--out", type=Path, default=Path.home() / "aim_clips")
    args = ap.parse_args()

    cam = Picamera2()
    print("mode      asked sensor  got   missed  find ms (med/p99)  cpu all/own   exp us  gain  paper/black  disk px  noise px  noise mm")
    for size, fps in MODES:
        try:
            r = run_mode(cam, size, fps, args.seconds, args.save, args.out)
        except Exception as e:  # a mode the driver refuses should not stop the rest
            print(f"{size[0]}x{size[1]} {fps:>5}  failed: {e}")
            try:
                cam.stop()
            except Exception:
                pass
            continue
        line = (f"{r['mode']:<9} {r['asked']:>5} {r['sensor_fps']:>6.1f} {r['got_fps']:>6.1f} {r['missed_pct']:>6.1f}%"
                f"  {r['proc_med']:>6.2f} /{r['proc_p99']:>6.2f}     {r['cpu_all']:>4.0f}%/{r['cpu_own']:>4.0f}%"
                f"  {r['exp_us']:>6} {r['gain']:>5.1f}  {r['paper']:>5.0f}/{r['black']:<5.0f}")
        if "noise_px" in r:
            mm_px = DISK_MM / r["disk_px"]
            line += f"  {r['disk_px']:>6.1f}  {r['noise_px']:>8.3f}  {r['noise_px'] * mm_px:>8.3f}"
        else:
            line += f"  disk not found ({r['tracked']}/{r['frames']} frames)"
        print(line, flush=True)
        if "saved" in r:
            print(f"          saved {r['saved']}")
    cam.close()


if __name__ == "__main__":
    main()
