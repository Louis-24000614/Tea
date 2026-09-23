import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector, Button


def read_csv(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = list(reader)
    return header, rows


def get_float(rows, name):
    return [float(r[name]) for r in rows]


def compute_speed(rows):
    t_abs = get_float(rows, "timestamp_sec")
    x, y, z = get_float(rows, "x"), get_float(rows, "y"), get_float(rows, "z")
    t0 = t_abs[0]
    t = [v - t0 for v in t_abs]
    speed = [0.0]
    for i in range(1, len(rows)):
        dt = t_abs[i] - t_abs[i - 1]
        dist = math.sqrt((x[i] - x[i - 1]) ** 2 + (y[i] - y[i - 1]) ** 2 + (z[i] - z[i - 1]) ** 2)
        speed.append(dist / dt if dt > 0 else 0.0)
    return t, x, y, z, speed


def moving_average(values, window):
    out = []
    half = window // 2
    for i in range(len(values)):
        a, b = max(0, i - half), min(len(values), i + half + 1)
        out.append(sum(values[a:b]) / (b - a))
    return out


def save_crop(header, rows, t, tmin, tmax, out_path):
    keep = [i for i, ti in enumerate(t) if tmin <= ti <= tmax]
    if not keep:
        raise ValueError("No rows selected. Please choose a wider time range.")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows[keep[0]:keep[-1] + 1])
    print(f"Saved: {out_path}")
    print(f"Time range: {t[keep[0]]:.3f}s ~ {t[keep[-1]]:.3f}s")
    print(f"Rows: {keep[0] + 1} ~ {keep[-1] + 1}, count={len(keep)}")


def auto_crop(header, rows, t, speed_smooth, threshold, padding, out_path):
    idx = [i for i, v in enumerate(speed_smooth) if v > threshold]
    if not idx:
        tmin, tmax = 0.0, t[-1]
    else:
        tmin = max(0.0, t[idx[0]] - padding)
        tmax = min(t[-1], t[idx[-1]] + padding)
    save_crop(header, rows, t, tmin, tmax, out_path)


def interactive_crop(header, rows, t, x, y, z, speed, speed_smooth, out_path):
    selected = {"tmin": t[0], "tmax": t[-1]}

    fig = plt.figure(figsize=(13, 8))
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.plot(x, y, z, linewidth=0.8)
    ax1.scatter(x[0], y[0], z[0], s=60, marker="o", label="start")
    ax1.scatter(x[-1], y[-1], z[-1], s=60, marker="^", label="end")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("z")
    ax1.set_title("3D trajectory")
    ax1.legend()

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(t, x, label="x")
    ax2.plot(t, y, label="y")
    ax2.plot(t, z, label="z")
    ax2.set_title("position vs time")
    ax2.set_xlabel("time(s)")
    ax2.legend()

    ax3 = fig.add_subplot(2, 1, 2)
    ax3.plot(t, speed, linewidth=0.6, label="raw speed")
    ax3.plot(t, speed_smooth, linewidth=1.0, label="smoothed speed")
    ax3.set_title("Drag on this panel to select crop range, then click Save")
    ax3.set_xlabel("time(s)")
    ax3.legend()

    span_lines = []
    def redraw_span(tmin, tmax):
        nonlocal span_lines
        for artist in span_lines:
            artist.remove()
        span_lines = [
            ax2.axvspan(tmin, tmax, alpha=0.15),
            ax3.axvspan(tmin, tmax, alpha=0.15),
        ]
        fig.canvas.draw_idle()

    def onselect(tmin, tmax):
        selected["tmin"], selected["tmax"] = min(tmin, tmax), max(tmin, tmax)
        redraw_span(selected["tmin"], selected["tmax"])

    span = SpanSelector(ax3, onselect, "horizontal", useblit=True, interactive=True)

    save_ax = fig.add_axes([0.82, 0.015, 0.12, 0.05])
    save_button = Button(save_ax, "Save crop")
    def on_save(event):
        save_crop(header, rows, t, selected["tmin"], selected["tmax"], out_path)
    save_button.on_clicked(on_save)

    redraw_span(selected["tmin"], selected["tmax"])
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize and crop robot trajectory CSV.")
    parser.add_argument("--csv", required=True, help="input trajectory csv")
    parser.add_argument("--out", default="cropped_trajectory.csv", help="output cropped csv")
    parser.add_argument("--mode", choices=["interactive", "auto"], default="interactive")
    parser.add_argument("--threshold", type=float, default=0.005, help="auto crop speed threshold, m/s")
    parser.add_argument("--padding", type=float, default=0.2, help="auto crop padding, seconds")
    parser.add_argument("--smooth-window", type=int, default=41, help="moving average window in samples")
    args = parser.parse_args()

    header, rows = read_csv(args.csv)
    required = {"timestamp_sec", "x", "y", "z"}
    if not required.issubset(set(header)):
        raise ValueError(f"CSV must contain columns: {required}")

    t, x, y, z, speed = compute_speed(rows)
    speed_smooth = moving_average(speed, args.smooth_window)

    if args.mode == "auto":
        auto_crop(header, rows, t, speed_smooth, args.threshold, args.padding, args.out)
    else:
        interactive_crop(header, rows, t, x, y, z, speed, speed_smooth, args.out)


if __name__ == "__main__":
    main()
