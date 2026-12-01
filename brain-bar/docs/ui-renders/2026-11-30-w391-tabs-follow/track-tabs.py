"""Per-frame measurement of a BrainBar window recording (2x, recorded from the window's top-left).
page  = how far the page strip has moved, in pages (cross-correlation of a content band between frames)
sel   = where the tab selection's centre is, in tabs (brightest run in the capsule, above the labels)
Usage: track.py <mov> <out.csv> [fps]"""
import csv, shutil, subprocess, sys
import numpy as np

mov, out = sys.argv[1], sys.argv[2]


def tool(name):
    """The tool's absolute path, so no process starts from a bare name."""
    path = shutil.which(name)
    if not path:
        sys.exit(f"{name} not found on PATH")
    return path

fps = float(sys.argv[3]) if len(sys.argv) > 3 else 30
probe = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", mov], capture_output=True, text=True, check=True).stdout.strip().split(",")
W, H = int(probe[0]), int(probe[1])  # the recording's own size (record-tabs.swift captures the window at 2x)
cmd = [tool("ffmpeg"), "-v", "error", "-i", mov, "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
raw = subprocess.run(cmd, capture_output=True, check=True).stdout
if len(raw) % (W * H):
    sys.exit(f"decoded {len(raw)} bytes, not a whole number of {W}x{H} frames")
n = len(raw) // (W * H)
frames = np.frombuffer(raw[: n * W * H], dtype=np.uint8).reshape(n, H, W).astype(np.float32)

cap_y = 52  # capsule centre row (26 pt)
row = frames[0, cap_y]
bg = row[W - 40]
xs = np.where(np.abs(row[300 : W - 300] - bg) > 6)[0] + 300
cap0, cap1 = int(xs[0]), int(xs[-1])
sel_y = cap_y - 36 + 14  # 7 pt below the capsule's top: inside the selection, above the labels

def selection_centre(f):
    r = f[sel_y, cap0 + 6 : cap1 - 6]
    base = np.median(r)
    on = r > base + 6
    longest, start = (0, 0), None
    for i, lit in enumerate(on):
        if lit and start is None:
            start = i
        if (not lit or i == len(on) - 1) and start is not None:
            end = i if not lit else i + 1
            if end - start > longest[1] - longest[0]:
                longest = (start, end)
            start = None
    if longest[1] - longest[0] < 20:
        return None
    return cap0 + 6 + (longest[0] + longest[1]) / 2

band = slice(130, 1000)
def profile(frame):
    means = frame[band].mean(axis=0)
    return means - means.mean()

shift_total = 0.0
prev = profile(frames[0])
rows = []
sel0 = selection_centre(frames[0])
for k in range(n):
    if k:
        cur = profile(frames[k])
        best, bests = 0, -1e18
        for s in range(-160, 161):
            a = prev[max(0, s) : W + min(0, s)]
            b = cur[max(0, -s) : W - max(0, s)]
            c = float(np.dot(a, b)) / len(a)
            if c > bests:
                bests, best = c, s
        shift_total += best
        prev = cur
    rows.append([k / fps, -shift_total / W, selection_centre(frames[k])])

# Tab centres from the selection at rest: tab 0 at frame 0; later rests give the others (filled by the caller).
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["t", "page", "sel_x_px"])
    for t, p, s in rows:
        w.writerow([f"{t:.3f}", f"{p:.4f}", "" if s is None else f"{s:.1f}"])
print(f"frames {n} capsule px {cap0}..{cap1} sel0 {sel0}")
