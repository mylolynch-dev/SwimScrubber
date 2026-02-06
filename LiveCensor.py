#!/usr/bin/env python3
# Authors: Robert Hoze & Mylo Lynch
# LDAPs: hoze & mylol

"""
Video censoring app (Blackout or Blur) with polygon masking.

Sources:
  1) File: process an existing video.
  2) Screen Mirror: capture a user-chosen desktop region (e.g., scrcpy window).

Behavior:
  - After polygon (and ROI if Blur), recording starts automatically.
  - Screen Mirror recordings are saved to ./recordings/<timestamped>.mp4
  - File output is saved next to the input file (like the original).

Requirements:
  - opencv-python (and opencv-contrib-python for Blur/CSRT)
  - mss  (for Screen Mirror)
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import os
import sys
import traceback
import time
from datetime import datetime
import mss  # desktop region capture

# --------- Tunables ---------
BLUR_KERNEL = (51, 51)     # background blur strength (odd integers)
CLEAR_MARGIN = 40          # extra clear area around the tracked swimmer (pixels)
SHOW_PREVIEW = True        # show a live preview window during processing
TARGET_FPS = 30            # capture rate for screen mirror
# ----------------------------

def ensure_odd(k):
    a, b = k
    if a % 2 == 0: a += 1
    if b % 2 == 0: b += 1
    return (max(3, a), max(3, b))

def rect_to_int(r):
    x, y, w, h = r
    return int(x), int(y), int(w), int(h)

def expand_bbox(x, y, w, h, pad, W, H):
    x = max(0, x - pad)
    y = max(0, y - pad)
    w = min(W - x, w + 2*pad)
    h = min(H - y, h + 2*pad)
    return x, y, w, h

# --- Polygon UI helpers ---
class PolyDrawer:
    def __init__(self, win_name, img):
        self.win = win_name
        self.base = img.copy()
        self.preview = img.copy()
        self.points = []
        self.done = False
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win, self.on_mouse)

    def on_mouse(self, event, x, y, flags, param):
        if self.done: return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            self.redraw()

    def redraw(self):
        self.preview = self.base.copy()
        for i, p in enumerate(self.points):
            cv2.circle(self.preview, p, 4, (0, 255, 255), -1)
            if i > 0:
                cv2.line(self.preview, self.points[i-1], self.points[i], (0, 255, 255), 2)
        if len(self.points) > 2:
            cv2.line(self.preview, self.points[-1], self.points[0], (0, 200, 200), 1)
        cv2.putText(self.preview,
                    "Draw polygon: L-Click=add, Z=undo, R=reset, ENTER=done, ESC=cancel",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)

    def run(self):
        self.redraw()
        while True:
            cv2.imshow(self.win, self.preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):  # ENTER
                if len(self.points) >= 3:
                    self.done = True; break
            elif key == 27:      # ESC
                self.points = []; break
            elif key in (ord('z'), ord('Z')):
                if self.points:
                    self.points.pop(); self.redraw()
            elif key in (ord('r'), ord('R')):
                self.points = []; self.redraw()
        cv2.destroyWindow(self.win)
        return self.points

def polygon_mask(shape_hw, points):
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(points) >= 3:
        pts = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask

def _flush_windows():
    try:
        for _ in range(3):
            cv2.waitKey(1)
    except Exception:
        pass

# ------------- Core per-frame processing -------------
def _build_tracker():
    try:
        tracker = cv2.legacy.TrackerCSRT_create()
    except AttributeError:
        if hasattr(cv2, "TrackerCSRT_create"):
            tracker = cv2.TrackerCSRT_create()
        else:
            raise RuntimeError("OpenCV build missing CSRT (install opencv-contrib-python).")
    return tracker

def _process_frame(frame, mode, lane_mask, tracker_state, W, H, blur_k):
    if mode == "blackout":
        result = frame.copy()
        result[lane_mask == 0] = (0, 0, 0)
        return result, None

    # blur mode
    tracker, ok_trk, box = tracker_state
    if ok_trk:
        x, y, w, h = rect_to_int(box)
    else:
        x, y, w, h = 0, 0, 0, 0

    blurred = cv2.GaussianBlur(frame, blur_k, 0)

    if w > 0 and h > 0:
        x, y, w, h = expand_bbox(x, y, w, h, CLEAR_MARGIN, W, H)
        rect_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.rectangle(rect_mask, (x, y), (x + w, y + h), 255, -1)
        clear_mask = cv2.bitwise_and(rect_mask, lane_mask)
    else:
        clear_mask = np.zeros((H, W), dtype=np.uint8)

    clear_mask3 = cv2.merge([clear_mask, clear_mask, clear_mask])
    result = np.where(clear_mask3 == 255, frame, blurred)
    return result, (x, y, w, h)

# ------------- File pipeline (unchanged behavior) -------------
def process_video(in_path, mode="blur", status_cb=None):
    cap = None
    out = None
    try:
        if status_cb: status_cb("Opening video...")
        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError("Could not open video.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ok, first = cap.read()
        if not ok:
            raise RuntimeError("Could not read first frame.")

        # Polygon for BOTH modes
        disp = first.copy()
        drawer = PolyDrawer("Draw Polygon (lane/area)", disp)
        poly_pts = drawer.run()
        if len(poly_pts) < 3:
            raise RuntimeError("No/invalid polygon provided (cancelled).")
        lane_mask = polygon_mask((H, W), poly_pts)

        # Output next to input (original behavior)
        suffix = "_blackout_poly.mp4" if mode == "blackout" else "_focused_poly.mp4"
        out_path = Path(in_path).with_name(f"{Path(in_path).stem}{suffix}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
        if not out.isOpened():
            raise RuntimeError("Could not create output video.")

        if SHOW_PREVIEW:
            cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Preview", min(1280, W), min(720, H))

        if mode == "blackout":
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok: break
                idx += 1
                if status_cb and total and idx % 10 == 0:
                    status_cb(f"Processing {idx}/{total} ({int(100*idx/max(1,total))}%)")

                result = frame.copy()
                result[lane_mask == 0] = (0, 0, 0)

                if SHOW_PREVIEW:
                    show = result.copy()
                    cv2.polylines(show, [np.array(poly_pts, dtype=np.int32)], True, (0, 255, 0), 2)
                    cv2.imshow("Preview", show)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                out.write(result)

        else:
            # Blur with CSRT tracking
            guided = first.copy()
            overlay = guided.copy()
            cv2.polylines(overlay, [np.array(poly_pts, dtype=np.int32)], True, (0, 255, 0), 2)
            guided = overlay
            cv2.putText(guided, "Select the SWIMMER to track, then press ENTER.",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)

            sel_box = cv2.selectROI("Swimmer", guided, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow("Swimmer")
            if sel_box == (0, 0, 0, 0):
                raise RuntimeError("No swimmer selected.")

            tracker = _build_tracker()
            tracker.init(first, sel_box)

            blur_k = ensure_odd(BLUR_KERNEL)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0

            while True:
                ok, frame = cap.read()
                if not ok: break
                idx += 1
                if status_cb and total and idx % 10 == 0:
                    status_cb(f"Processing {idx}/{total} ({int(100*idx/max(1,total))}%)")

                ok_trk, box = tracker.update(frame)
                if ok_trk:
                    x, y, w, h = rect_to_int(box)
                else:
                    x, y, w, h = 0, 0, 0, 0

                blurred = cv2.GaussianBlur(frame, blur_k, 0)

                if w > 0 and h > 0:
                    x, y, w, h = expand_bbox(x, y, w, h, CLEAR_MARGIN, W, H)
                    rect_mask = np.zeros((H, W), dtype=np.uint8)
                    cv2.rectangle(rect_mask, (x, y), (x + w, y + h), 255, -1)
                    clear_mask = cv2.bitwise_and(rect_mask, lane_mask)
                else:
                    clear_mask = np.zeros((H, W), dtype=np.uint8)

                clear_mask3 = cv2.merge([clear_mask, clear_mask, clear_mask])
                result = np.where(clear_mask3 == 255, frame, blurred)

                if SHOW_PREVIEW:
                    show = result.copy()
                    cv2.polylines(show, [np.array(poly_pts, dtype=np.int32)], True, (0, 255, 0), 2)
                    if w > 0 and h > 0:
                        cv2.rectangle(show, (x, y), (x + w, y + h), (255, 255, 0), 2)
                    cv2.imshow("Preview", show)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                out.write(result)

        if status_cb: status_cb("Finalizing…")
        return str(out_path)

    finally:
        try:
            if cap is not None: cap.release()
        except Exception: pass
        try:
            if out is not None: out.release()
        except Exception: pass
        try:
            cv2.destroyAllWindows()
        except Exception: pass
        _flush_windows()

# ------------- Screen-mirror pipeline (auto-record to ./recordings) -------------
def process_screen(mode="blackout", bbox=None, status_cb=None, target_fps=TARGET_FPS):
    """
    - bbox=(x,y,w,h) absolute screen coords to capture (e.g., scrcpy video area)
    - Auto-records to ./recordings with timestamped MP4 filename.
    - ESC to stop.
    """
    status_cb = status_cb or (lambda s: None)
    if not bbox or len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
        raise RuntimeError("Invalid screen capture region (bbox).")

    # output directory: ./recordings
    recordings_dir = os.path.join(os.getcwd(), "recordings")
    os.makedirs(recordings_dir, exist_ok=True)

    x0, y0, w0, h0 = map(int, bbox)
    monitor = {"left": x0, "top": y0, "width": w0, "height": h0}
    out = None

    try:
        with mss.mss() as sct:
            status_cb("Capturing first frame…")
            first_rgba = np.array(sct.grab(monitor))
            first = cv2.cvtColor(first_rgba, cv2.COLOR_BGRA2BGR)
            H, W = first.shape[:2]
            fps = float(target_fps)

            # Polygon
            drawer = PolyDrawer("Draw Polygon (lane/area)", first.copy())
            poly_pts = drawer.run()
            if len(poly_pts) < 3:
                raise RuntimeError("No/invalid polygon provided (cancelled).")
            lane_mask = polygon_mask((H, W), poly_pts)

            # Optional ROI (Blur only)
            tracker = None
            blur_k = None
            if mode == "blur":
                guided = first.copy()
                overlay = guided.copy()
                cv2.polylines(overlay, [np.array(poly_pts, dtype=np.int32)], True, (0, 255, 0), 2)
                guided = overlay
                cv2.putText(guided, "Select the SWIMMER to track, then press ENTER.",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)
                sel_box = cv2.selectROI("Swimmer", guided, showCrosshair=True, fromCenter=False)
                cv2.destroyWindow("Swimmer")
                if sel_box == (0, 0, 0, 0):
                    raise RuntimeError("No swimmer selected.")
                tracker = _build_tracker()
                tracker.init(first, sel_box)
                blur_k = ensure_odd(BLUR_KERNEL)

            # Recorder (auto start)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            suffix = "blackout" if mode == "blackout" else "focused"
            out_path = os.path.join(recordings_dir, f"screen_{suffix}_{ts}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
            if not out.isOpened():
                raise RuntimeError("Could not create output video.")
            status_cb(f"Recording → {out_path}")

            # Preview
            if SHOW_PREVIEW:
                cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Preview", min(1280, W), min(720, H))

            # Main loop
            frame_interval = 1.0 / max(1e-6, fps)
            t_next = time.perf_counter()
            status_cb("Live (Screen): ESC=stop (recording is ON)")

            while True:
                now = time.perf_counter()
                if now < t_next:
                    time.sleep(t_next - now)
                t_next += frame_interval

                rgba = np.array(sct.grab(monitor))
                frame = cv2.cvtColor(rgba, cv2.COLOR_BGRA2BGR)

                if mode == "blur":
                    ok_trk, box = tracker.update(frame)
                    result, rect = _process_frame(frame, mode, lane_mask, (tracker, ok_trk, box), W, H, blur_k)
                else:
                    result, rect = _process_frame(frame, mode, lane_mask, (None, None, None), W, H, None)

                if SHOW_PREVIEW:
                    show = result.copy()
                    cv2.polylines(show, [np.array(poly_pts, dtype=np.int32)], True, (0, 255, 0), 2)
                    if rect:
                        x,y,w,h = rect
                        if w > 0 and h > 0:
                            cv2.rectangle(show, (x,y), (x+w,y+h), (255,255,0), 2)
                    cv2.putText(show, "ESC=stop  (REC)", (20, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)
                    cv2.imshow("Preview", show)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                out.write(result)

            status_cb("Finalizing…")
            return out_path

    finally:
        try:
            if out is not None: out.release()
        except Exception: pass
        try:
            cv2.destroyAllWindows()
        except Exception: pass
        _flush_windows()

# ---------------- GUI wrapper ----------------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Swim Focus: File or Screen Mirror")
        self.mode_var = tk.StringVar(value="blackout")
        self.src_var  = tk.StringVar(value="screen")  # "file" or "screen"
        self.path_var = tk.StringVar()
        self.screen_bbox = None  # (x, y, w, h)

        # Source selector
        tk.Label(root, text="Source:").grid(row=0, column=0, padx=8, pady=(10,2), sticky="w")
        srcf = tk.Frame(root); srcf.grid(row=1, column=0, columnspan=2, padx=8, pady=(0,4), sticky="w")
        tk.Radiobutton(srcf, text="File",          variable=self.src_var, value="file").pack(side="left")
        tk.Radiobutton(srcf, text="Screen Mirror", variable=self.src_var, value="screen").pack(side="left")

        # File widgets
        self.file_row = tk.Frame(root); self.file_row.grid(row=2, column=0, columnspan=2, padx=8, pady=2, sticky="we")
        tk.Label(self.file_row, text="Video file:").pack(side="left")
        tk.Entry(self.file_row, textvariable=self.path_var, width=54).pack(side="left", padx=6)
        tk.Button(self.file_row, text="Browse", command=self.browse).pack(side="left")

        # Screen-mirror widgets
        self.screen_row = tk.Frame(root); self.screen_row.grid(row=3, column=0, columnspan=2, padx=8, pady=2, sticky="w")
        tk.Label(self.screen_row, text="Screen Mirror:").pack(side="left")
        tk.Button(self.screen_row, text="Pick region", command=self.pick_screen_region).pack(side="left", padx=(6,12))

        # Mode selection (common)
        f = tk.Frame(root); f.grid(row=4, column=0, columnspan=2, padx=8, pady=(6,2), sticky="w")
        tk.Label(f, text="Mode:").pack(side="left", padx=(0,8))
        tk.Radiobutton(f, text="Blackout (no tracking)", variable=self.mode_var, value="blackout").pack(side="left")
        tk.Radiobutton(f, text="Blur (track 1 swimmer)", variable=self.mode_var, value="blur").pack(side="left")

        # Start + status
        self.start_btn = tk.Button(root, text="Start", command=self.run, width=32)
        self.start_btn.grid(row=5, column=0, columnspan=2, padx=8, pady=(8,4))

        self.status = tk.StringVar(value="Idle.")
        tk.Label(root, textvariable=self.status, fg="#555").grid(row=6, column=0, columnspan=2, padx=8, pady=(2,10), sticky="w")
        root.grid_columnconfigure(0, weight=1)

        # Enable/disable rows based on source
        def on_src_change(*_):
            src = self.src_var.get()
            is_file   = (src == "file")
            is_screen = (src == "screen")
            for w in self.file_row.winfo_children():
                w.configure(state=("normal" if is_file else "disabled"))
            for w in self.screen_row.winfo_children():
                w.configure(state=("normal" if is_screen else "disabled"))
        self.src_var.trace_add("write", on_src_change)
        on_src_change()

    def browse(self):
        fp = filedialog.askopenfilename(
            title="Select video",
            filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi *.m4v"), ("All files","*.*")]
        )
        if fp: self.path_var.set(fp)

    def set_status(self, s):
        self.status.set(s); self.root.update_idletasks()

    def pick_screen_region(self):
        """Take a desktop screenshot and let the user drag a rectangle (cv2.selectROI)."""
        with mss.mss() as sct:
            mon = sct.monitors[1]  # primary monitor
            shot = np.array(sct.grab(mon))
            img = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)

        cv2.namedWindow("Pick Screen Region", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Pick Screen Region", min(1280, img.shape[1]), min(720, img.shape[0]))
        r = cv2.selectROI("Pick Screen Region", img, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow("Pick Screen Region")

        if r == (0,0,0,0):
            messagebox.showwarning("Screen region", "No region selected.")
            return

        x, y, w, h = map(int, r)
        with mss.mss() as sct:
            mon = sct.monitors[1]
            abs_x = mon["left"] + x
            abs_y = mon["top"] + y
        self.screen_bbox = (abs_x, abs_y, w, h)
        self.set_status(f"Screen region set: {self.screen_bbox}")

    def run(self):
        mode = self.mode_var.get()
        src  = self.src_var.get()

        self.start_btn.config(state="disabled")
        self.set_status("Working…")

        try:
            if src == "file":
                p = self.path_var.get().strip()
                if not p or not os.path.exists(p):
                    messagebox.showwarning("Select file", "Please choose a valid video file.")
                    return
                outp = process_video(p, mode=mode, status_cb=self.set_status)
                if outp:
                    messagebox.showinfo("Completed", f"Saved:\n{outp}")
                else:
                    messagebox.showinfo("Completed", "Done.")
            else:  # screen
                if not self.screen_bbox:
                    messagebox.showwarning("Pick region", "Click 'Pick region' first to select the mirrored video area.")
                    return
                outp = process_screen(mode=mode, bbox=self.screen_bbox, status_cb=self.set_status, target_fps=TARGET_FPS)
                if outp:
                    messagebox.showinfo("Completed", f"Saved:\n{outp}")
                else:
                    messagebox.showinfo("Completed", "Stopped.")
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("Error", str(e))
            self.set_status("Error.")
        finally:
            self.start_btn.config(state="normal")
            self.set_status("Idle.")

def main():
    root = tk.Tk()
    App(root)
    root.mainloop()

if __name__ == "__main__":
    main()

