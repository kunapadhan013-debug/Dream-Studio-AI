
import os
import sys
import time
import threading
import copy
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageOps, ImageDraw

from engine.ai_analysis import AIAnalysisEngine
from engine.decision_engine import DecisionEngine
from engine.ai_restore import AIRestoreEngine

APP_NAME = "Dream Studio AI V3.2 Alpha Build 001"
MODEL_NAME = "face_detection_yunet_2023mar.onnx"
PREVIEW_MAX = 1400
MAX_FACES = 12


def resource_path(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = max(1, (ax2 - ax1) * (ay2 - ay1))
    ab = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(aa + ab - inter)


def _box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def _center_distance_ratio(a, b):
    acx, acy = _box_center(a)
    bcx, bcy = _box_center(b)
    aw, ah = max(1, a[2]-a[0]), max(1, a[3]-a[1])
    bw, bh = max(1, b[2]-b[0]), max(1, b[3]-b[1])
    dist = ((acx-bcx)**2 + (acy-bcy)**2) ** 0.5
    return dist / max(1.0, min((aw+ah)*0.5, (bw+bh)*0.5))


def merge_faces(items, threshold=0.22):
    # Same face can be found by the full image and several overlapping tiles.
    # Keep only one best-scoring detection for each physical face.
    ordered = sorted(items, key=lambda d: (d.get("score", 0.0),
        (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])), reverse=True)
    kept = []
    for item in ordered:
        duplicate_index = None
        for idx, other in enumerate(kept):
            overlap = iou(item["box"], other["box"])
            close_center = _center_distance_ratio(item["box"], other["box"]) < 0.42
            # Containment catches a small tile box sitting inside a larger full-frame box.
            ax1, ay1, ax2, ay2 = item["box"]
            bx1, by1, bx2, by2 = other["box"]
            inter_w = max(0, min(ax2,bx2)-max(ax1,bx1))
            inter_h = max(0, min(ay2,by2)-max(ay1,by1))
            inter = inter_w*inter_h
            area_small = max(1, min((ax2-ax1)*(ay2-ay1), (bx2-bx1)*(by2-by1)))
            containment = inter/area_small > 0.68
            if overlap >= threshold or close_center or containment:
                duplicate_index = idx
                break
        if duplicate_index is None:
            kept.append(item)
        elif item.get("score",0) > kept[duplicate_index].get("score",0):
            kept[duplicate_index] = item
    return kept[:MAX_FACES]



class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1450x900")
        self.minsize(1160, 740)
        self.configure(bg="#0b0f15")

        self.original_full = None
        self.original_preview = None
        self.result_preview = None
        self.file_path = None

        self.faces = []
        self.selected_face = None
        self.history = []
        self.redo_history = []
        self.operation_history = []
        self.redo_operation_history = []
        self.edit_operations = []
        self.original_exif = None
        self.original_icc = None
        self.before_tk = None
        self.after_tk = None
        self.header_logo_tk = None
        self.brand_logo_tk = None

        self.busy = False
        self.cancel_requested = False

        # Batch state must exist before Home Dashboard is shown.
        self.batch_running = False
        self.batch_total = 0
        self.batch_done = 0

        self.status = tk.StringVar(value="Ready")
        self.progress_text = tk.StringVar(value="")
        self.selected_text = tk.StringVar(value="Selected Face: None")
        self.brightness_text = tk.StringVar(value="Brightness: --")
        self.intensity = tk.IntVar(value=60)
        self.zoom_factor = 1.0
        self.zoom_percent = tk.IntVar(value=100)
        self.horizontal_position = tk.IntVar(value=50)
        self.vertical_position = tk.IntVar(value=50)
        self.pan_x = 0
        self.pan_y = 0
        self.pan_start = None
        self.display_transform = None
        self.brush_mode = tk.StringVar(value="select")
        self.brush_size = tk.IntVar(value=70)
        self.brush_feather = tk.IntVar(value=55)
        self.brush_strength = tk.IntVar(value=55)
        self.brush_points = []
        self.brush_drawing = False
        self.brush_cursor = None
        self.analysis_running = False
        self.analysis_result = None
        self.analysis_faces_var = tk.StringVar(value="--")
        self.analysis_persons_var = tk.StringVar(value="--")
        self.analysis_exposure_var = tk.StringVar(value="Waiting")
        self.analysis_highlights_var = tk.StringVar(value="Waiting")
        self.analysis_shadows_var = tk.StringVar(value="Waiting")
        self.analysis_wb_var = tk.StringVar(value="Waiting")
        self.analysis_noise_var = tk.StringVar(value="Waiting")
        self.analysis_sharpness_var = tk.StringVar(value="Waiting")
        self.analysis_score_var = tk.StringVar(value="-- / 100")
        self.analysis_quality_var = tk.StringVar(value="Open a photo")
        self.analysis_recommendation_var = tk.StringVar(value="Photo analysis will appear here.")

        self.model_path = resource_path(MODEL_NAME)
        self.ai_analyzer = AIAnalysisEngine(face_detector=self._find_faces)
        self.decision_engine = DecisionEngine()
        self.restore_engine = AIRestoreEngine()
        self.restore_quality_mode = "Balanced"
        if not os.path.exists(self.model_path):
            messagebox.showerror(
                "Model Missing",
                f"{MODEL_NAME} nahi mila.\nPehle setup_engine.bat chalaiye."
            )
            self.destroy()
            return

        self._style()
        self._build_ui()
        self._build_home_dashboard()
        self.show_home_dashboard()

    def _style(self):
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass

        base_font = ("Segoe UI Semibold", 9)
        s.configure(
            "TButton", background="#273244", foreground="white",
            borderwidth=0, relief="flat", padding=(10, 6), font=base_font
        )
        s.map(
            "TButton",
            background=[("pressed", "#162033"), ("active", "#334155")],
            foreground=[("disabled", "#64748b")]
        )

        styles = {
            "Home.TButton": ("#1e3a8a", "#2563eb", "#172554"),
            "Open.TButton": ("#1d4ed8", "#3b82f6", "#1e40af"),
            "Auto.TButton": ("#7c3aed", "#8b5cf6", "#5b21b6"),
            "Save.TButton": ("#059669", "#10b981", "#047857"),
            "Batch.TButton": ("#6d28d9", "#8b5cf6", "#4c1d95"),
            "Detect.TButton": ("#0369a1", "#0ea5e9", "#075985"),
            "Dark.TButton": ("#c2410c", "#f97316", "#9a3412"),
            "Retouch.TButton": ("#be185d", "#ec4899", "#9d174d"),
            "Eraser.TButton": ("#b91c1c", "#ef4444", "#991b1b"),
            "Undo.TButton": ("#b45309", "#f59e0b", "#92400e"),
            "Redo.TButton": ("#0e7490", "#06b6d4", "#155e75"),
            "Reset.TButton": ("#475569", "#64748b", "#334155"),
            "Zoom.TButton": ("#0369a1", "#38bdf8", "#075985"),
            "Green.TButton": ("#059669", "#10b981", "#047857"),
            "Accent.TButton": ("#7c3aed", "#8b5cf6", "#5b21b6"),
            "Orange.TButton": ("#c2410c", "#f97316", "#9a3412"),
        }
        for name, (normal, active, pressed) in styles.items():
            s.configure(
                name, background=normal, foreground="white",
                borderwidth=0, relief="flat", padding=(11, 7), font=base_font
            )
            s.map(
                name,
                background=[("pressed", pressed), ("active", active)],
                foreground=[("disabled", "#94a3b8")]
            )

        s.configure(
            "Premium.Horizontal.TScale",
            troughcolor="#263244", background="#38bdf8",
            bordercolor="#111827", lightcolor="#38bdf8",
            darkcolor="#0284c7"
        )
        s.configure("TProgressbar", troughcolor="#1f2631", background="#8b5cf6")

    def _build_ui(self):
        self.header = tk.Frame(self, bg="#111720", height=76)
        header = self.header
        header.pack(fill="x")
        header.pack_propagate(False)

        title = tk.Frame(header, bg="#111720")
        title.pack(side="left", padx=18, pady=9)
        tk.Label(
            title, text="DREAM STUDIO AI",
            bg="#111720", fg="white",
            font=("Segoe UI Semibold", 19)
        ).pack(anchor="w")
        tk.Label(
            title, text="FACE RETOUCH • AI PHOTO ANALYSIS • FULL QUALITY",
            bg="#111720", fg="#9ca3af",
            font=("Segoe UI", 9)
        ).pack(anchor="w")

        ttk.Button(
            header, text="Home", style="Home.TButton",
            command=self.show_home_dashboard
        ).pack(side="right", padx=6, pady=20)

        ttk.Button(header, text="Open Photo", style="Open.TButton", command=self.open_photo).pack(
            side="right", padx=(6, 14), pady=20
        )
        ttk.Button(
            header, text="Save Maximum Quality", style="Save.TButton",
            command=self.save_result
        ).pack(side="right", padx=6, pady=20)
        ttk.Button(
            header, text="Auto Retouch", style="Auto.TButton",
            command=self.auto_retouch
        ).pack(side="right", padx=6, pady=20)

        ttk.Button(
            header, text="Batch Process", style="Batch.TButton",
            command=self.start_batch_processing
        ).pack(side="right", padx=6, pady=20)

        self.body = tk.Frame(self, bg="#0b0f15")
        body = self.body
        body.pack(side="top", fill="both", expand=True)

        left = tk.Frame(body, bg="#111720", width=350)
        left.pack(side="left", fill="y", padx=(10, 5), pady=8)
        left.pack_propagate(False)

        center = tk.Frame(body, bg="#0b0f15")
        center.pack(side="left", fill="both", expand=True, padx=(5, 5), pady=8)

        self.analysis_panel = tk.Frame(
            body, bg="#111720", width=300,
            highlightbackground="#26364d", highlightthickness=1
        )
        self.analysis_panel.pack(side="right", fill="y", padx=(5, 10), pady=8)
        self.analysis_panel.pack_propagate(False)
        self._build_analysis_panel(self.analysis_panel)

        self._section(left, "Detection")
        ttk.Button(left, text="Detect All Faces", style="Detect.TButton", command=self.detect_all).pack(
            fill="x", padx=10, pady=2
        )
        detect_row = tk.Frame(left, bg="#111720")
        detect_row.pack(fill="x", padx=10, pady=2)
        ttk.Button(detect_row, text="Undetect", command=self.undetect_all).pack(
            side="left", fill="x", expand=True, padx=(0, 3)
        )
        ttk.Button(detect_row, text="Detect Again", command=self.detect_all).pack(
            side="left", fill="x", expand=True, padx=(3, 0)
        )
        select_row = tk.Frame(left, bg="#111720")
        select_row.pack(fill="x", padx=10, pady=2)
        ttk.Button(select_row, text="Select All", command=self.select_all_faces).pack(
            side="left", fill="x", expand=True, padx=(0, 3)
        )
        ttk.Button(select_row, text="Deselect All", command=self.deselect_all_faces).pack(
            side="left", fill="x", expand=True, padx=(3, 0)
        )

        self._section(left, "Selected Face")
        tk.Label(
            left, textvariable=self.selected_text,
            bg="#111720", fg="#fbbf24",
            font=("Segoe UI Semibold", 10)
        ).pack(anchor="w", padx=10)
        tk.Label(
            left, textvariable=self.brightness_text,
            bg="#111720", fg="#d1d5db",
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=14, pady=(2, 6))

        nav = tk.Frame(left, bg="#111720")
        nav.pack(fill="x", padx=10)
        ttk.Button(nav, text="Previous", command=self.previous_face).pack(
            side="left", expand=True, fill="x", padx=(0, 3)
        )
        ttk.Button(nav, text="Next", command=self.next_face).pack(
            side="left", expand=True, fill="x", padx=(3, 0)
        )

        for text, command in [
            ("Dark Face Fix — Selected", lambda: self.run_selected("dark")),
            ("Skin Smooth — Selected", lambda: self.run_selected("smooth")),
            ("Face Glow — Selected", lambda: self.run_selected("glow")),
            ("Detail Enhance — Selected", lambda: self.run_selected("detail")),
        ]:
            ttk.Button(left, text=text, command=command).pack(
                fill="x", padx=10, pady=2
            )

        self._section(left, "Automatic / All Faces")
        auto_row = tk.Frame(left, bg="#111720")
        auto_row.pack(fill="x", padx=10, pady=2)
        ttk.Button(
            auto_row, text="Auto Retouch",
            style="Auto.TButton",
            command=self.auto_retouch
        ).pack(side="left", fill="x", expand=True, padx=(0, 2))
        ttk.Button(
            auto_row, text="Dark Faces", style="Dark.TButton",
            command=self.auto_dark_faces
        ).pack(side="left", fill="x", expand=True, padx=(2, 0))

        ttk.Button(
            left, text="Retouch Enabled",
            style="Retouch.TButton",
            command=self.retouch_all
        ).pack(fill="x", padx=10, pady=2)

        self._section(left, "Intensity")
        self.amount_label = tk.Label(
            left, text="60%", bg="#111720", fg="#c4b5fd",
            font=("Segoe UI Semibold", 9)
        )
        self.amount_label.pack(anchor="e", padx=10)
        ttk.Scale(
            left, from_=10, to=100,
            variable=self.intensity,
            command=lambda _: self.amount_label.config(
                text=f"{self.intensity.get()}%"
            )
        ).pack(fill="x", padx=10)

        self._section(left, "Smart Local Brush")
        brush_modes = tk.Frame(left, bg="#111720")
        brush_modes.pack(fill="x", padx=10, pady=1)
        for label_text, mode, style_name in [
            ("Select", "select", "Detect.TButton"),
            ("Dark", "dark", "Dark.TButton"),
            ("Retouch", "retouch", "Retouch.TButton"),
            ("Eraser", "erase", "Eraser.TButton"),
        ]:
            ttk.Button(
                brush_modes, text=label_text, style=style_name,
                command=lambda m=mode: self.set_brush_mode(m)
            ).pack(side="left", fill="x", expand=True, padx=1)

        tk.Label(
            left, text="Size / Feather / Strength",
            bg="#111720", fg="#9ca3af", font=("Segoe UI", 8)
        ).pack(anchor="w", padx=14, pady=(3, 0))

        brush_sliders = tk.Frame(left, bg="#111720")
        brush_sliders.pack(fill="x", padx=10)
        ttk.Scale(
            brush_sliders, from_=10, to=220,
            variable=self.brush_size
        ).pack(fill="x")
        ttk.Scale(
            brush_sliders, from_=0, to=100,
            variable=self.brush_feather
        ).pack(fill="x")
        ttk.Scale(
            brush_sliders, from_=5, to=100,
            variable=self.brush_strength
        ).pack(fill="x")

        self._section(left, "History")
        history_row = tk.Frame(left, bg="#111720")
        history_row.pack(fill="x", padx=10, pady=2)
        ttk.Button(history_row, text="Undo", style="Undo.TButton", command=self.undo).pack(
            side="left", fill="x", expand=True, padx=(0, 3)
        )
        ttk.Button(history_row, text="Redo", style="Redo.TButton", command=self.redo).pack(
            side="left", fill="x", expand=True, padx=(3, 0)
        )
        ttk.Button(left, text="Reset", style="Reset.TButton", command=self.reset).pack(
            fill="x", padx=10, pady=2
        )

        brand = tk.Frame(
            left, bg="#0d121a",
            highlightbackground="#2d3748",
            highlightthickness=1
        )
        brand.pack(fill="x", padx=14, pady=(8, 4))

        tk.Label(
            brand,
            text="DREAM STUDIO  •  WhatsApp 7609888825",
            bg="#0d121a", fg="#9ca3af",
            font=("Segoe UI", 8)
        ).pack(pady=5)

        tk.Label(
            left,
            text="Face box par click: Select / Deselect\n"
                 "Blue = Current  Green = Selected  Gray = Deselected\n"
                 "Brush mode select karke After photo par paint kijiye.",
            bg="#111720", fg="#9ca3af",
            justify="left", font=("Segoe UI", 8)
        ).pack(anchor="w", padx=14, pady=(14, 0))

        top = tk.Frame(center, bg="#0b0f15")
        top.pack(fill="x", pady=(0, 6))
        tk.Label(
            top, text="Before fixed • After side zoomable",
            bg="#0b0f15", fg="white",
            font=("Segoe UI Semibold", 13)
        ).pack(side="left")
        self.info = tk.Label(top, text="", bg="#0b0f15", fg="#9ca3af")
        self.info.pack(side="right")

        viewer = tk.Frame(
            center, bg="#121821",
            highlightbackground="#2d3748", highlightthickness=1
        )
        viewer.pack(fill="both", expand=True)

        labels = tk.Frame(viewer, bg="#121821")
        labels.pack(fill="x")
        tk.Label(labels, text="BEFORE", bg="#121821", fg="#cbd5e1").pack(
            side="left", padx=12, pady=7
        )
        tk.Label(labels, text="AFTER — SELECT FACE OR PAINT SMART BRUSH", bg="#121821", fg="#cbd5e1").pack(
            side="right", padx=12, pady=7
        )

        images = tk.Frame(viewer, bg="#0a0e14")
        images.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        images.pack_propagate(False)
        images.grid_columnconfigure(0, weight=1, uniform="preview")
        images.grid_columnconfigure(1, weight=1, uniform="preview")
        images.grid_rowconfigure(0, weight=1)

        self.before_label = tk.Canvas(
            images,
            bg="#070a0f",
            highlightthickness=0,
            bd=0,
            cursor="arrow"
        )
        self.before_label.grid(
            row=0, column=0, sticky="nsew", padx=(0, 3)
        )
        self.before_label.create_text(
            10, 10,
            text="Open a photo",
            fill="#64748b",
            font=("Segoe UI", 13),
            anchor="nw",
            tags=("placeholder",)
        )

        self.after_label = tk.Canvas(
            images,
            bg="#070a0f",
            highlightthickness=0,
            bd=0,
            cursor="arrow"
        )
        self.after_label.grid(
            row=0, column=1, sticky="nsew", padx=(3, 0)
        )
        self.after_label.create_text(
            10, 10,
            text="Edited preview",
            fill="#64748b",
            font=("Segoe UI", 13),
            anchor="nw",
            tags=("placeholder",)
        )
        self.after_label.bind("<ButtonPress-1>", self.on_after_press)
        self.after_label.bind("<B1-Motion>", self.on_after_drag)
        self.after_label.bind("<ButtonRelease-1>", self.on_after_release)
        self.after_label.bind("<Motion>", self.on_brush_motion)
        self.after_label.bind("<Leave>", self.on_brush_leave)
        self.after_label.bind("<MouseWheel>", self.on_mouse_wheel)
        self.after_label.bind("<Button-4>", self.on_mouse_wheel)
        self.after_label.bind("<Button-5>", self.on_mouse_wheel)
        self.after_label.bind("<ButtonPress-2>", self.start_pan)
        self.after_label.bind("<B2-Motion>", self.do_pan)

        # Navigation controls are placed directly below the AFTER photo only.
        navigation = tk.Frame(center, bg="#101722")
        navigation.pack(fill="x", pady=(6, 0))
        navigation.grid_columnconfigure(0, weight=1, uniform="preview-half")
        navigation.grid_columnconfigure(1, weight=1, uniform="preview-half")

        before_spacer = tk.Frame(navigation, bg="#101722")
        before_spacer.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        tk.Label(
            before_spacer, text="BEFORE — Fixed Preview",
            bg="#101722", fg="#64748b", font=("Segoe UI", 8)
        ).pack(pady=7)

        after_nav = tk.Frame(
            navigation, bg="#111b2a",
            highlightbackground="#26364d", highlightthickness=1
        )
        after_nav.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        quick = tk.Frame(after_nav, bg="#111b2a")
        quick.pack(fill="x", padx=10, pady=(7, 3))
        tk.Label(
            quick, text="AFTER ZOOM", bg="#111b2a", fg="#7dd3fc",
            font=("Segoe UI Semibold", 9)
        ).pack(side="left")
        self.zoom_value_label = tk.Label(
            quick, textvariable=self.zoom_percent,
            bg="#111b2a", fg="white", font=("Segoe UI Semibold", 9)
        )
        self.zoom_value_label.pack(side="left", padx=(6, 0))
        tk.Label(
            quick, text="%", bg="#111b2a", fg="white",
            font=("Segoe UI Semibold", 9)
        ).pack(side="left")
        for label_text, command in [
            ("Fit", self.fit_to_screen),
            ("100%", self.zoom_100),
            ("200%", lambda: self.set_zoom_percent(200)),
            ("400%", lambda: self.set_zoom_percent(400)),
        ]:
            ttk.Button(
                quick, text=label_text, style="Zoom.TButton", command=command
            ).pack(side="right", padx=2)

        zoom_line = tk.Frame(after_nav, bg="#111b2a")
        zoom_line.pack(fill="x", padx=10, pady=2)
        tk.Label(
            zoom_line, text="Zoom", width=11, anchor="w",
            bg="#111b2a", fg="#cbd5e1", font=("Segoe UI", 8)
        ).pack(side="left")
        self.zoom_slider = ttk.Scale(
            zoom_line, from_=100, to=800,
            variable=self.zoom_percent,
            command=self.on_zoom_slider,
            style="Premium.Horizontal.TScale"
        )
        self.zoom_slider.pack(side="left", fill="x", expand=True)

        horizontal_line = tk.Frame(after_nav, bg="#111b2a")
        horizontal_line.pack(fill="x", padx=10, pady=2)
        tk.Label(
            horizontal_line, text="Left ↔ Right", width=11, anchor="w",
            bg="#111b2a", fg="#cbd5e1", font=("Segoe UI", 8)
        ).pack(side="left")
        self.pan_slider = ttk.Scale(
            horizontal_line, from_=0, to=100,
            variable=self.horizontal_position,
            command=self.on_horizontal_slider,
            style="Premium.Horizontal.TScale"
        )
        self.pan_slider.pack(side="left", fill="x", expand=True)

        vertical_line = tk.Frame(after_nav, bg="#111b2a")
        vertical_line.pack(fill="x", padx=10, pady=(2, 8))
        tk.Label(
            vertical_line, text="Up ↕ Down", width=11, anchor="w",
            bg="#111b2a", fg="#cbd5e1", font=("Segoe UI", 8)
        ).pack(side="left")
        self.vertical_pan_slider = ttk.Scale(
            vertical_line, from_=0, to=100,
            variable=self.vertical_position,
            command=self.on_vertical_slider,
            style="Premium.Horizontal.TScale"
        )
        self.vertical_pan_slider.pack(side="left", fill="x", expand=True)

        self.footer = tk.Frame(self, bg="#111720", height=50)
        footer = self.footer
        footer.pack(side="bottom", fill="x")
        footer.pack_propagate(False)
        footer.pack_propagate(False)

        tk.Label(
            footer, textvariable=self.status,
            bg="#111720", fg="#d1d5db"
        ).pack(side="left", padx=10)

        tk.Label(
            footer,
            text="TRIAL VERSION  •  Dream Studio  •  WhatsApp 7609888825",
            bg="#111720", fg="#64748b",
            font=("Segoe UI", 8)
        ).pack(side="left", padx=10)

        self.progress = ttk.Progressbar(
            footer, mode="indeterminate", length=180
        )
        self.progress.pack(side="right", padx=14, pady=15)

        tk.Label(
            footer, textvariable=self.progress_text,
            bg="#111720", fg="#c4b5fd"
        ).pack(side="right")

    def _analysis_row(self, parent, label_text, variable):
        row = tk.Frame(parent, bg="#111720")
        row.pack(fill="x", padx=14, pady=3)
        tk.Label(
            row, text=label_text, bg="#111720", fg="#94a3b8",
            font=("Segoe UI", 9)
        ).pack(side="left")
        tk.Label(
            row, textvariable=variable, bg="#111720", fg="white",
            font=("Segoe UI Semibold", 9)
        ).pack(side="right")

    def _build_analysis_panel(self, panel):
        header = tk.Frame(panel, bg="#172033", height=56)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="AI ANALYSIS", bg="#172033", fg="#7dd3fc",
            font=("Segoe UI Semibold", 15)
        ).pack(side="left", padx=14, pady=15)
        ttk.Button(
            header, text="Auto Fix", style="Save.TButton",
            command=self.ai_auto_fix
        ).pack(side="right", padx=(4, 10), pady=11)
        ttk.Button(
            header, text="Analyze", style="Auto.TButton",
            command=self.analyze_photo
        ).pack(side="right", padx=4, pady=11)

        tk.Label(
            panel, text="HUMAN DETECTION", bg="#111720", fg="#64748b",
            font=("Segoe UI Semibold", 8)
        ).pack(anchor="w", padx=14, pady=(14, 5))
        self._analysis_row(panel, "Verified faces", self.analysis_faces_var)
        self._analysis_row(panel, "Persons (face-based)", self.analysis_persons_var)

        ttk.Separator(panel, orient="horizontal").pack(fill="x", padx=12, pady=10)
        tk.Label(
            panel, text="PHOTO QUALITY", bg="#111720", fg="#64748b",
            font=("Segoe UI Semibold", 8)
        ).pack(anchor="w", padx=14, pady=(0, 5))
        self._analysis_row(panel, "Exposure", self.analysis_exposure_var)
        self._analysis_row(panel, "Highlights", self.analysis_highlights_var)
        self._analysis_row(panel, "Shadows", self.analysis_shadows_var)
        self._analysis_row(panel, "White balance", self.analysis_wb_var)
        self._analysis_row(panel, "Noise", self.analysis_noise_var)
        self._analysis_row(panel, "Sharpness", self.analysis_sharpness_var)

        score_card = tk.Frame(
            panel, bg="#0d1420", highlightbackground="#334155",
            highlightthickness=1
        )
        score_card.pack(fill="x", padx=12, pady=(12, 8))
        tk.Label(
            score_card, text="AI QUALITY SCORE", bg="#0d1420", fg="#94a3b8",
            font=("Segoe UI Semibold", 8)
        ).pack(anchor="w", padx=12, pady=(10, 2))
        tk.Label(
            score_card, textvariable=self.analysis_score_var,
            bg="#0d1420", fg="#fbbf24",
            font=("Segoe UI Semibold", 22)
        ).pack(anchor="w", padx=12)
        self.analysis_score_bar = ttk.Progressbar(
            score_card, mode="determinate", maximum=100
        )
        self.analysis_score_bar.pack(fill="x", padx=12, pady=(4, 5))
        tk.Label(
            score_card, textvariable=self.analysis_quality_var,
            bg="#0d1420", fg="#cbd5e1", font=("Segoe UI", 9)
        ).pack(anchor="w", padx=12, pady=(0, 10))

        tk.Label(
            panel, text="AI RECOMMENDATION", bg="#111720", fg="#64748b",
            font=("Segoe UI Semibold", 8)
        ).pack(anchor="w", padx=14, pady=(8, 5))
        rec = tk.Label(
            panel, textvariable=self.analysis_recommendation_var,
            bg="#0d1420", fg="#dbeafe", justify="left", anchor="nw",
            wraplength=255, font=("Segoe UI", 9), padx=10, pady=10
        )
        rec.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        tk.Label(
            panel,
            text="Analyze first, then Auto Fix applies only the corrections the photo needs.",
            bg="#111720", fg="#64748b", wraplength=260,
            justify="left", font=("Segoe UI", 8)
        ).pack(anchor="w", padx=14, pady=(0, 12))

    def _build_home_dashboard(self):
        self.home_dashboard = tk.Frame(self, bg="#090d13")

        top = tk.Frame(self.home_dashboard, bg="#111720", height=108)
        top.pack(fill="x")
        top.pack_propagate(False)

        try:
            logo = Image.open(resource_path("dream_studio_logo.png")).convert("RGBA")
            logo.thumbnail((84, 84), Image.Resampling.LANCZOS)
            self.dashboard_logo_tk = ImageTk.PhotoImage(logo)
            tk.Label(top, image=self.dashboard_logo_tk, bg="#111720", bd=0).pack(
                side="left", padx=(22, 12), pady=10
            )
        except Exception:
            self.dashboard_logo_tk = None

        title_box = tk.Frame(top, bg="#111720")
        title_box.pack(side="left", pady=18)
        tk.Label(
            title_box, text="DREAM STUDIO AI",
            bg="#111720", fg="white",
            font=("Segoe UI Semibold", 26)
        ).pack(anchor="w")
        tk.Label(
            title_box, text="Professional Offline Wedding Studio Suite",
            bg="#111720", fg="#60a5fa",
            font=("Segoe UI Semibold", 11)
        ).pack(anchor="w")
        tk.Label(
            top, text="V3.2 Alpha 001 Professional Polish",
            bg="#111720", fg="#64748b",
            font=("Segoe UI Semibold", 10)
        ).pack(side="right", padx=22)

        content = tk.Frame(self.home_dashboard, bg="#090d13")
        content.pack(fill="both", expand=True, padx=42, pady=26)
        tk.Label(
            content, text="Choose a Module",
            bg="#090d13", fg="white",
            font=("Segoe UI Semibold", 20)
        ).pack(anchor="w", pady=(0, 14))

        grid = tk.Frame(content, bg="#090d13")
        grid.pack(fill="both", expand=True)

        modules = [
            ("FACE RETOUCH", "Auto Retouch • Smart Brush • Batch Retouch", "#2563eb", self.open_face_retouch_workspace, True),
            ("COLOUR GRADING", "Auto Colour • Wedding Presets • Reference Match", "#7c3aed", lambda: self.show_coming_soon("Colour Grading"), False),
            ("ALBUM DESIGN", "Auto Album • Manual Design • PSD Templates", "#db2777", lambda: self.show_coming_soon("Album Design"), False),
            ("AI BACKGROUND", "Background Change • Sky Replace • Object Remove", "#059669", lambda: self.show_coming_soon("AI Background"), False),
            ("PASSPORT PHOTO", "Auto Crop • Background • Print Layout", "#0891b2", lambda: self.show_coming_soon("Passport Photo"), False),
            ("AI PROMPT STUDIO", "Countdown • Identity Lock • AI Design", "#9333ea", lambda: self.show_coming_soon("AI Prompt Studio"), False),
            ("AI ANALYSIS", "Analyze Photo • Recommended Fix • Quality Score", "#d97706", self.open_ai_analysis_workspace, True),
            ("SETTINGS", "Performance • Export • Application Preferences", "#475569", lambda: self.show_coming_soon("Settings"), False),
        ]

        for index, (name, description, accent, command, ready) in enumerate(modules):
            row, col = divmod(index, 4)
            card = tk.Frame(
                grid, bg="#111720",
                highlightbackground="#263241",
                highlightthickness=1,
                width=325, height=205
            )
            card.grid(row=row, column=col, sticky="nsew", padx=10, pady=10)
            card.grid_propagate(False)

            tk.Frame(card, bg=accent, height=7).pack(fill="x")
            tk.Label(
                card, text=name,
                bg="#111720", fg="white",
                font=("Segoe UI Semibold", 17)
            ).pack(anchor="w", padx=20, pady=(23, 8))
            tk.Label(
                card, text=description,
                bg="#111720", fg="#94a3b8",
                justify="left", wraplength=275,
                font=("Segoe UI", 10)
            ).pack(anchor="w", padx=20)
            tk.Label(
                card, text="READY" if ready else "COMING NEXT",
                bg="#111720", fg="#34d399" if ready else "#64748b",
                font=("Segoe UI Semibold", 8)
            ).pack(anchor="w", padx=20, pady=(17, 4))
            ttk.Button(
                card, text="Open Module" if ready else "Preview",
                command=command
            ).pack(anchor="w", padx=20, pady=(4, 15))

        for column in range(4):
            grid.grid_columnconfigure(column, weight=1, uniform="module")
        for row in range(2):
            grid.grid_rowconfigure(row, weight=1, uniform="module")

        bottom = tk.Frame(self.home_dashboard, bg="#111720", height=44)
        bottom.pack(fill="x")
        bottom.pack_propagate(False)
        tk.Label(
            bottom, text="Dream Studio Photography & Videography",
            bg="#111720", fg="#cbd5e1",
            font=("Segoe UI Semibold", 9)
        ).pack(side="left", padx=18)
        tk.Label(
            bottom, text="Contact 8249142660  •  WhatsApp 7609888825",
            bg="#111720", fg="#64748b",
            font=("Segoe UI", 8)
        ).pack(side="right", padx=18)

    def show_home_dashboard(self):
        if self.busy or getattr(self, "batch_running", False):
            self.status.set("Processing complete hone ke baad Home kholiye")
            return
        self.header.pack_forget()
        self.body.pack_forget()
        self.footer.pack_forget()
        self.home_dashboard.pack(fill="both", expand=True)
        self.title("Dream Studio AI V3.2 Alpha 001 Face Retouch Stable")

    def open_face_retouch_workspace(self):
        self.home_dashboard.pack_forget()
        self.header.pack(side="top", fill="x")
        self.footer.pack(side="bottom", fill="x")
        self.body.pack(side="top", fill="both", expand=True)
        self.title("Dream Studio AI V3.2 Alpha 001 Face Retouch Stable — Face Retouch")
        self.status.set("Face Retouch workspace ready")

    def open_ai_analysis_workspace(self):
        self.open_face_retouch_workspace()
        self.status.set("AI Analysis workspace ready — open a photo")

    def show_coming_soon(self, module_name):
        messagebox.showinfo(
            module_name,
            f"{module_name} module next development phase mein add hoga.\n\n"
            "Abhi Face Retouch module fully working hai."
        )

    def _section(self, parent, text):
        tk.Label(
            parent, text=text.upper(),
            bg="#111720", fg="#9ca3af",
            font=("Segoe UI Semibold", 9)
        ).pack(anchor="w", padx=14, pady=(14, 7))

    def _create_detector(self, width, height, threshold):
        return cv2.FaceDetectorYN.create(
            self.model_path, "",
            (int(width), int(height)),
            float(threshold), 0.30, 5000
        )

    def _verify_face_geometry(self, face, width, height):
        x, y, fw, fh = [float(v) for v in face[:4]]
        score = float(face[-1])
        if score < 0.36 or fw < 18 or fh < 18:
            return False
        if fw > width * 0.75 or fh > height * 0.85:
            return False
        if fw / max(fh, 1) < 0.48 or fw / max(fh, 1) > 1.55:
            return False
        pts = np.array([(face[i], face[i+1]) for i in range(4, 14, 2)], dtype=np.float32)
        # YuNet order: right eye, left eye, nose, right mouth, left mouth.
        local_x = (pts[:,0] - x) / max(fw, 1)
        local_y = (pts[:,1] - y) / max(fh, 1)
        if np.any(local_x < -0.08) or np.any(local_x > 1.08) or np.any(local_y < -0.08) or np.any(local_y > 1.10):
            return False
        eye1, eye2, nose, mouth1, mouth2 = pts
        eye_y = (eye1[1] + eye2[1]) * 0.5
        mouth_y = (mouth1[1] + mouth2[1]) * 0.5
        eye_distance = abs(eye1[0] - eye2[0])
        mouth_distance = abs(mouth1[0] - mouth2[0])
        # Reject flowers/lights where predicted features do not form a plausible face.
        if eye_distance < fw * 0.16 or eye_distance > fw * 0.78:
            return False
        if mouth_distance < fw * 0.10 or mouth_distance > fw * 0.72:
            return False
        if not (eye_y + fh*0.06 < nose[1] < mouth_y):
            return False
        if mouth_y - eye_y < fh * 0.20:
            return False
        return True

    def _detect_region(self, bgr, ox=0, oy=0, threshold=0.45):
        h, w = bgr.shape[:2]
        detector = self._create_detector(w, h, threshold)
        _, faces = detector.detect(bgr)
        found = []
        if faces is None:
            return found
        for face in faces:
            if not self._verify_face_geometry(face, w, h):
                continue
            x, y, fw, fh = face[:4]
            found.append({
                "box": (int(x)+ox, int(y)+oy, int(x+fw)+ox, int(y+fh)+oy),
                "score": float(face[-1]),
                "landmarks": [(int(face[i])+ox, int(face[i+1])+oy) for i in range(4,14,2)],
            })
        return found

    def _find_faces(self, image):
        bgr = cv2.cvtColor(
            np.array(image.convert("RGB")),
            cv2.COLOR_RGB2BGR
        )
        h, w = bgr.shape[:2]
        detections = []

        for threshold in (0.62, 0.48):
            detections.extend(self._detect_region(bgr, threshold=threshold))

        for cols, rows, overlap, threshold in [
            (2, 2, 0.22, 0.48),
            (3, 2, 0.24, 0.42),
            (4, 3, 0.26, 0.36),
        ]:
            bw = w / cols
            bh = h / rows
            px = int(bw * overlap)
            py = int(bh * overlap)

            for row in range(rows):
                for col in range(cols):
                    x1 = max(0, int(col * bw) - px)
                    y1 = max(0, int(row * bh) - py)
                    x2 = min(w, int((col + 1) * bw) + px)
                    y2 = min(h, int((row + 1) * bh) + py)

                    detections.extend(
                        self._detect_region(
                            bgr[y1:y2, x1:x2],
                            x1, y1, threshold
                        )
                    )

        faces = merge_faces(detections)
        faces = sorted(faces, key=lambda f: f["box"][0])

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        for face in faces:
            x1, y1, x2, y2 = face["box"]
            roi = gray[
                max(0, y1):min(gray.shape[0], y2),
                max(0, x1):min(gray.shape[1], x2)
            ]
            face["brightness"] = float(roi.mean()) if roi.size else 0.0

        return faces

    def open_photo(self):
        path = filedialog.askopenfilename(
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ]
        )
        if not path:
            return

        try:
            opened = Image.open(path)
            self.original_icc = opened.info.get("icc_profile")
            exif = opened.getexif()
            full = ImageOps.exif_transpose(opened).convert("RGB")
            # Pixels are now physically rotated; reset EXIF Orientation to avoid
            # a second rotation in Windows, phones, or other viewers.
            if exif:
                exif[274] = 1
                self.original_exif = exif.tobytes()
            else:
                self.original_exif = None
            preview = full.copy()
            if max(preview.size) > PREVIEW_MAX:
                ratio = PREVIEW_MAX / max(preview.size)
                preview = preview.resize(
                    (
                        max(1, int(preview.width * ratio)),
                        max(1, int(preview.height * ratio)),
                    ),
                    Image.Resampling.LANCZOS
                )

            self.original_full = full
            self.original_preview = preview
            self.result_preview = preview.copy()
            self.file_path = Path(path)

            self.faces = []
            self.selected_face = None
            self.history.clear()
            self.redo_history.clear()
            self.operation_history.clear()
            self.redo_operation_history.clear()
            self.edit_operations.clear()
            self.update_selected_ui()

            self.info.config(
                text=f"{full.width} × {full.height}px | {self.file_path.name}"
            )
            self.status.set("Photo opened — AI analysis starting")
            self.refresh()
            self.reset_analysis_panel()
            self.after(120, lambda: self.analyze_photo(auto=True))
        except Exception as exc:
            messagebox.showerror("Open Error", str(exc))

    def reset_analysis_panel(self):
        self.analysis_result = None
        self.analysis_faces_var.set("--")
        self.analysis_persons_var.set("--")
        for variable in (
            self.analysis_exposure_var, self.analysis_highlights_var,
            self.analysis_shadows_var, self.analysis_wb_var,
            self.analysis_noise_var, self.analysis_sharpness_var,
        ):
            variable.set("Analyzing…")
        self.analysis_score_var.set("-- / 100")
        self.analysis_quality_var.set("Analyzing photo")
        self.analysis_recommendation_var.set("Please wait…")
        self.analysis_score_bar["value"] = 0

    @staticmethod
    def _status_text(value, good_range, warning_range=None, low_label="Low", high_label="High"):
        low, high = good_range
        if low <= value <= high:
            return "Good"
        if value < low:
            return low_label
        return high_label

    def _analyze_image(self, image):
        report = self.ai_analyzer.analyze(image)
        report["recommendations"] = "\n".join(
            f"• {item}" for item in report.get("recommendations", [])
        )
        return report

    def analyze_photo(self, auto=False):
        if self.original_preview is None:
            if not auto:
                messagebox.showwarning("No Photo", "Pehle photo open kijiye.")
            return
        if self.analysis_running:
            return
        self.analysis_running = True
        self.reset_analysis_panel()
        self.status.set("AI analyzing photo…")

        image = self.original_preview.copy()
        def worker():
            try:
                result = self._analyze_image(image)
                self.after(0, lambda: self._analysis_done(result))
            except Exception as exc:
                self.after(0, lambda: self._analysis_error(exc))
        threading.Thread(target=worker, daemon=True).start()

    def _analysis_done(self, result):
        self.analysis_running = False
        self.analysis_result = result
        self.analysis_faces_var.set(str(len(result["faces"])))
        self.analysis_persons_var.set(str(result["persons"]))
        self.analysis_exposure_var.set(result["exposure"])
        self.analysis_highlights_var.set(result["highlights"])
        self.analysis_shadows_var.set(result["shadows"])
        self.analysis_wb_var.set(result["white_balance"])
        self.analysis_noise_var.set(result["noise"])
        self.analysis_sharpness_var.set(result["sharpness"])
        self.analysis_score_var.set(f'{result["score"]} / 100')
        self.analysis_quality_var.set(result["quality"])
        self.analysis_recommendation_var.set(
            result["recommendations"]
            + f"\n\nComplexity: {result.get('complexity', '--')}"
            + f"\nSmart Upscale: {result.get('upscale_factor', 1)}x"
        )
        self.analysis_score_bar["value"] = result["score"]
        self.status.set("AI analysis completed")

        # Reuse verified detections without changing current selection workflow.
        if not self.faces and result["faces"]:
            self.faces = copy.deepcopy(result["faces"])
            for face in self.faces:
                face["enabled"] = True
            self.selected_face = 0
            self.update_selected_ui()
            self.refresh()

    def _analysis_error(self, exc):
        self.analysis_running = False
        self.analysis_quality_var.set("Analysis failed")
        self.analysis_recommendation_var.set(str(exc))
        self.status.set("AI analysis failed")

    def _apply_global_correction(self, image, operation):
        return self.restore_engine.apply_global(
            image,
            operation.get("mode", ""),
            float(operation.get("amount", 0.0)),
        )

    def ai_auto_fix(self):
        """Analyze and automatically apply only recommended corrections."""
        if self.original_preview is None:
            messagebox.showwarning("No Photo", "Pehle photo open kijiye.")
            return
        if self.analysis_running:
            self.status.set("AI analysis complete hone dijiye")
            return

        # Analyze synchronously inside the worker when report is not ready/stale.
        def worker():
            result = self.analysis_result
            if result is None:
                result = self._analyze_image(self.original_preview.copy())

            decision = self.decision_engine.decide(
                result, quality_mode=self.restore_quality_mode
            )
            self._push_history()
            image = self.result_preview.copy()
            applied = []

            image, global_ops, global_labels = self.restore_engine.restore_global(
                image, decision
            )
            self.edit_operations.extend(global_ops)
            applied.extend(global_labels)

            # Legacy condition block is skipped because Decision Engine handled globals.
            if False and result["exposure"] == "Low":
                op = {"type": "global", "mode": "exposure", "amount": 0.42}
                image = self._apply_global_correction(image, op)
                self.edit_operations.append(op)
                applied.append("Exposure lift")
            elif result["exposure"] == "High":
                op = {"type": "global", "mode": "exposure", "amount": -0.34}
                image = self._apply_global_correction(image, op)
                self.edit_operations.append(op)
                applied.append("Exposure reduce")

            if result["highlights"] in {"High", "Clipped"}:
                amount = 0.58 if result["highlights"] == "Clipped" else 0.38
                op = {"type": "global", "mode": "highlights", "amount": amount}
                image = self._apply_global_correction(image, op)
                self.edit_operations.append(op)
                applied.append("Highlight recovery")

            if result["shadows"] in {"High", "Crushed"}:
                amount = 0.52 if result["shadows"] == "Crushed" else 0.34
                op = {"type": "global", "mode": "shadows", "amount": amount}
                image = self._apply_global_correction(image, op)
                self.edit_operations.append(op)
                applied.append("Shadow recovery")

            if result["white_balance"] != "Good":
                op = {"type": "global", "mode": "white_balance", "amount": 0.72}
                image = self._apply_global_correction(image, op)
                self.edit_operations.append(op)
                applied.append("White balance")

            if result["noise"] in {"Medium", "High"}:
                amount = 0.55 if result["noise"] == "High" else 0.32
                op = {"type": "global", "mode": "noise", "amount": amount}
                image = self._apply_global_correction(image, op)
                self.edit_operations.append(op)
                applied.append("Noise reduction")

            if result["sharpness"] in {"Soft", "Blurred"}:
                amount = 0.42 if result["sharpness"] == "Soft" else 0.26
                op = {"type": "global", "mode": "sharpness", "amount": amount}
                image = self._apply_global_correction(image, op)
                self.edit_operations.append(op)
                applied.append("Detail recovery")

            # Face corrections reuse verified detections from analysis.
            if result["faces"]:
                self.faces = copy.deepcopy(result["faces"])
                for face in self.faces:
                    face["enabled"] = True
                self.selected_face = 0

                values = np.array(
                    [face.get("brightness", 0.0) for face in self.faces],
                    dtype=np.float32
                )
                dark_indices = [i for i, value in enumerate(values) if value < 82]
                bright_indices = [i for i, value in enumerate(values) if value > 205]
                all_indices = list(range(len(self.faces)))
                intensity = self.intensity.get() / 100.0

                if dark_indices:
                    amount = min(0.84, max(0.15, decision.get("dark_face_strength", 0.0)) * intensity)
                    op = {"mode": "dark", "indices": dark_indices, "amount": amount}
                    image = self._effect_image(image, dark_indices, "dark", amount=amount)
                    self.edit_operations.append(op)
                    applied.append(f"Dark face fix ({len(dark_indices)})")

                # Gentle face retouch only; avoid plastic skin.
                for mode, amount in (
                    ("smooth", min(0.44, intensity * decision.get("face_restore", 0.42))),
                    ("detail", min(0.48, intensity * 0.44)),
                    ("glow", min(0.24, intensity * 0.20)),
                ):
                    op = {"mode": mode, "indices": all_indices, "amount": amount}
                    image = self._effect_image(image, all_indices, mode, amount=amount)
                    self.edit_operations.append(op)
                applied.append("Natural face retouch")

            # Update the visible report with applied actions.
            self.analysis_result = result
            action_text = (
                "AI AUTO FIX APPLIED\n\n• " + "\n• ".join(applied)
                if applied else
                "Photo already balanced — no strong correction applied."
            )
            self.after(0, lambda: self.analysis_recommendation_var.set(action_text))
            self.after(0, self.update_selected_ui)
            return image

        self._run_job("AI Analyze & Auto Fix", worker)

    def _run_job(self, title, worker):
        if self.busy:
            self.status.set("Processing already running")
            return
        if self.result_preview is None:
            messagebox.showwarning("No Photo", "Pehle photo open kijiye.")
            return

        self.busy = True
        self.progress.start(10)
        self.progress_text.set(title)
        self.status.set(title + "…")

        def runner():
            try:
                output = worker()
                self.after(0, lambda: self._job_done(title, output))
            except Exception as exc:
                self.after(0, lambda: self._job_error(exc))

        threading.Thread(target=runner, daemon=True).start()

    def _job_done(self, title, output):
        self.busy = False
        self.progress.stop()
        self.progress_text.set("")
        if output is not None:
            self.result_preview = output
            self.refresh()
        self.status.set(title + " completed")

    def _job_error(self, exc):
        self.busy = False
        self.progress.stop()
        self.progress_text.set("")
        self.status.set("Processing failed")
        messagebox.showerror("Processing Error", str(exc))

    def detect_all(self):
        def worker():
            self.faces = self._find_faces(self.original_preview)
            if not self.faces:
                raise RuntimeError("Koi face detect nahi hua.")
            for face in self.faces:
                face["enabled"] = True
            self.selected_face = 0
            return self.result_preview.copy()

        self._run_job("Detect All Faces", worker)

    def draw_face_boxes(self, image):
        bgr = cv2.cvtColor(
            np.array(image.convert("RGB")),
            cv2.COLOR_RGB2BGR
        )

        for index, face in enumerate(self.faces):
            x1, y1, x2, y2 = face["box"]
            current = index == self.selected_face
            enabled = face.get("enabled", True)
            if current and enabled:
                color = (255, 120, 0)   # Blue in BGR
                thickness = 4
            elif enabled:
                color = (0, 255, 0)     # Green
                thickness = 2
            else:
                color = (145, 145, 145) # Gray
                thickness = 2

            cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                bgr, f"Face {index + 1}",
                (x1, max(24, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 2, cv2.LINE_AA
            )

        self.after(0, self.update_selected_ui)

        return Image.fromarray(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        )

    def update_selected_ui(self):
        if self.selected_face is None or not self.faces:
            self.selected_text.set("Selected Face: None")
            self.brightness_text.set("Brightness: --")
            return

        face = self.faces[self.selected_face]
        state = "Selected" if face.get("enabled", True) else "Deselected"
        self.selected_text.set(
            f"Current Face: Face {self.selected_face + 1} ({state})"
        )
        self.brightness_text.set(
            f"Brightness: {face.get('brightness', 0):.1f}"
        )

    def set_brush_mode(self, mode):
        # Tool switching must never change zoom or viewport.
        saved_zoom = self.zoom_factor
        saved_zoom_percent = self.zoom_percent.get()
        saved_horizontal = self.horizontal_position.get()
        saved_vertical = self.vertical_position.get()

        self.brush_mode.set(mode)
        self.brush_cursor = None
        self.after_label.configure(
            cursor="crosshair" if mode != "select" else "arrow"
        )

        self.zoom_factor = saved_zoom
        self.zoom_percent.set(saved_zoom_percent)
        self.horizontal_position.set(saved_horizontal)
        self.vertical_position.set(saved_vertical)

        labels = {
            "select": "Face selection mode",
            "dark": "Dark Spot Brush active — zoom unchanged",
            "retouch": "Retouch Brush active — zoom unchanged",
            "erase": "Eraser Brush active — zoom unchanged",
        }
        self.status.set(labels.get(mode, mode))
        # No image redraw on tool switch: zoom and viewport remain untouched.

    def _display_to_image(self, event):
        if self.result_preview is None or not self.display_transform:
            return None
        tr = self.display_transform
        scale = max(float(tr.get("scale", 1.0)), 1e-8)
        x = (event.x + tr.get("crop_left", 0) - tr.get("offset_x", 0)) / scale
        y = (event.y + tr.get("crop_top", 0) - tr.get("offset_y", 0)) / scale
        if 0 <= x < self.result_preview.width and 0 <= y < self.result_preview.height:
            return float(x), float(y)
        return None

    def on_brush_motion(self, event):
        if self.brush_mode.get() == "select":
            if self.brush_cursor is not None:
                self.brush_cursor = None
                self.refresh()
            return

        zoom_before = self.zoom_factor
        horizontal_before = self.horizontal_position.get()
        vertical_before = self.vertical_position.get()

        self.brush_cursor = (event.x, event.y)
        self._show(self.after_label, self.result_preview, False, zoomed=True)

        # Defensive lock: cursor rendering cannot alter navigation.
        self.zoom_factor = zoom_before
        self.horizontal_position.set(horizontal_before)
        self.vertical_position.set(vertical_before)

    def on_brush_leave(self, event):
        if self.brush_cursor is not None:
            self.brush_cursor = None
            self._show(self.after_label, self.result_preview, False, zoomed=True)

    def on_after_press(self, event):
        if self.brush_mode.get() == "select":
            self.select_face_by_click(event)
            return
        point = self._display_to_image(event)
        if point is None:
            return
        self.brush_drawing = True
        self.brush_points = [point]
        self.status.set("Brush painting…")

    def on_after_drag(self, event):
        if not self.brush_drawing:
            return
        point = self._display_to_image(event)
        if point is not None:
            self.brush_points.append(point)

    def on_after_release(self, event):
        if not self.brush_drawing:
            return
        self.brush_drawing = False
        self.brush_cursor = None
        point = self._display_to_image(event)
        if point is not None:
            self.brush_points.append(point)
        if not self.brush_points:
            return

        self._push_history()

        w, h = self.result_preview.size
        normalized = [(x / w, y / h) for x, y in self.brush_points]
        operation = {
            "type": "brush",
            "mode": self.brush_mode.get(),
            "points": normalized,
            "size_norm": self.brush_size.get() / max(w, h),
            "feather": self.brush_feather.get() / 100.0,
            "strength": self.brush_strength.get() / 100.0,
        }
        self.edit_operations.append(operation)
        self.result_preview = self._apply_brush_operation(
            self.result_preview, operation, self.original_preview
        )
        self.brush_points = []
        self.refresh()
        self.status.set(f"{operation['mode'].title()} Brush applied")

    def _brush_mask(self, shape, operation):
        h, w = shape[:2]
        points = [
            (int(px * w), int(py * h))
            for px, py in operation.get("points", [])
        ]
        mask = np.zeros((h, w), dtype=np.uint8)
        radius = max(2, int(operation.get("size_norm", 0.03) * max(w, h) / 2))
        thickness = max(2, radius * 2)

        if len(points) == 1:
            cv2.circle(mask, points[0], radius, 255, -1, cv2.LINE_AA)
        elif points:
            for p1, p2 in zip(points, points[1:]):
                cv2.line(mask, p1, p2, 255, thickness, cv2.LINE_AA)
            cv2.circle(mask, points[0], radius, 255, -1, cv2.LINE_AA)
            cv2.circle(mask, points[-1], radius, 255, -1, cv2.LINE_AA)

        feather = float(operation.get("feather", 0.5))
        sigma = max(0.5, radius * (0.08 + feather * 0.45))
        return cv2.GaussianBlur(mask, (0, 0), sigma)

    def _apply_brush_operation(self, image, operation, original_image):
        src = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        original = cv2.cvtColor(
            np.array(original_image.resize(image.size, Image.Resampling.LANCZOS).convert("RGB")),
            cv2.COLOR_RGB2BGR
        )
        mask = self._brush_mask(src.shape, operation)
        strength = float(operation.get("strength", 0.55))
        mode = operation.get("mode", "retouch")

        if mode == "erase":
            effect = original
        elif mode == "dark":
            lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
            lifted = cv2.addWeighted(l, 0.40, clahe, 0.60, 8 + int(18 * strength))
            effect = cv2.cvtColor(cv2.merge([lifted, a, b]), cv2.COLOR_LAB2BGR)
        else:
            smooth = cv2.bilateralFilter(src, 11, 55, 45)
            hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
            hh, ss, vv = cv2.split(hsv)
            vv = cv2.convertScaleAbs(
                vv,
                alpha=1.02 + 0.04 * strength,
                beta=3 + 7 * strength
            )
            effect = cv2.cvtColor(cv2.merge([hh, ss, vv]), cv2.COLOR_HSV2BGR)

        out = self._blend(src, effect, mask, strength)
        return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))

    def select_face_by_click(self, event):
        if not self.faces or self.result_preview is None:
            return

        tr = self.display_transform
        if not tr:
            return
        img_x = int((event.x - tr["offset_x"] + tr["crop_left"]) / tr["scale"])
        img_y = int((event.y - tr["offset_y"] + tr["crop_top"]) / tr["scale"])

        for index, face in enumerate(self.faces):
            x1, y1, x2, y2 = face["box"]
            if x1 <= img_x <= x2 and y1 <= img_y <= y2:
                self.selected_face = index
                face["enabled"] = not face.get("enabled", True)
                self.update_selected_ui()
                self.refresh()
                state = "selected" if face["enabled"] else "deselected"
                self.status.set(f"Face {index + 1} {state}")
                break

    def undetect_all(self):
        if self.busy:
            return
        self.faces = []
        self.selected_face = None
        self.update_selected_ui()
        self.refresh()
        self.status.set("All detections cleared")

    def select_all_faces(self):
        if not self.faces:
            messagebox.showwarning("No Faces", "Pehle Detect All Faces kijiye.")
            return
        for face in self.faces:
            face["enabled"] = True
        if self.selected_face is None:
            self.selected_face = 0
        self.update_selected_ui()
        self.refresh()
        self.status.set(f"All {len(self.faces)} faces selected")

    def deselect_all_faces(self):
        if not self.faces:
            messagebox.showwarning("No Faces", "Pehle Detect All Faces kijiye.")
            return
        for face in self.faces:
            face["enabled"] = False
        self.update_selected_ui()
        self.refresh()
        self.status.set("All faces deselected")

    def _enabled_indices(self):
        return [i for i, face in enumerate(self.faces) if face.get("enabled", True)]

    def next_face(self):
        if not self.faces:
            return
        if self.selected_face is None:
            self.selected_face = 0
        else:
            self.selected_face = (self.selected_face + 1) % len(self.faces)
        self.update_selected_ui()
        self.refresh()

    def previous_face(self):
        if not self.faces:
            return
        if self.selected_face is None:
            self.selected_face = 0
        else:
            self.selected_face = (self.selected_face - 1) % len(self.faces)
        self.update_selected_ui()
        self.refresh()

    def _face_mask(self, shape, box):
        h, w = shape[:2]
        x1, y1, x2, y2 = box
        fw = max(1, x2 - x1)
        fh = max(1, y2 - y1)

        mask = np.zeros((h, w), dtype=np.uint8)
        # Full-face mask: cover forehead, both cheeks and chin.
        center_x = x1 + fw // 2
        center_y = y1 + int(fh * 0.47)
        cv2.ellipse(
            mask,
            (center_x, center_y),
            (int(fw * 0.58), int(fh * 0.63)),
            0, 0, 360, 255, -1
        )
        return cv2.GaussianBlur(
            mask, (0, 0), max(7, fw * 0.085)
        )

    @staticmethod
    def _blend(base, effect, mask, strength):
        alpha = (
            mask.astype(np.float32) / 255.0 * strength
        )[..., None]

        return np.clip(
            base * (1 - alpha) + effect * alpha,
            0, 255
        ).astype(np.uint8)

    def _effect_image(self, image, face_indices, mode, faces=None, amount=None):
        src = cv2.cvtColor(
            np.array(image.convert("RGB")),
            cv2.COLOR_RGB2BGR
        )
        if faces is None:
            faces = self.faces
        if amount is None:
            amount = self.intensity.get() / 100.0

        if mode == "smooth":
            effect = cv2.bilateralFilter(
                src, 11, 45 + int(35 * amount), 40
            )
            strength = 0.35 + 0.40 * amount

        elif mode == "glow":
            hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            v = cv2.convertScaleAbs(
                v, alpha=1.05 + 0.08 * amount,
                beta=5 + 8 * amount
            )
            effect = cv2.cvtColor(
                cv2.merge([h, s, v]),
                cv2.COLOR_HSV2BGR
            )
            strength = 0.45 + 0.30 * amount

        elif mode == "detail":
            blur = cv2.GaussianBlur(src, (0, 0), 1.1)
            effect = cv2.addWeighted(
                src, 1.0 + 0.75 * amount,
                blur, -0.75 * amount, 0
            )
            strength = 0.40 + 0.30 * amount

        else:
            lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l2 = cv2.createCLAHE(
                clipLimit=2.0 + 1.2 * amount,
                tileGridSize=(8, 8)
            ).apply(l)
            l2 = cv2.addWeighted(
                l, 0.30, l2, 0.70,
                6 + 12 * amount
            )
            effect = cv2.cvtColor(
                cv2.merge([l2, a, b]),
                cv2.COLOR_LAB2BGR
            )
            strength = 0.50 + 0.35 * amount

        out = src.copy()
        for index in face_indices:
            mask = self._face_mask(src.shape, faces[index]["box"])
            out = self._blend(out, effect, mask, strength)

        return Image.fromarray(
            cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        )

    def _push_history(self):
        if self.result_preview is None:
            return
        self.history.append(self.result_preview.copy())
        self.operation_history.append(copy.deepcopy(self.edit_operations))
        self.redo_history.clear()
        self.redo_operation_history.clear()

    def _restore_history_state(self, image, operations):
        self.result_preview = image.copy()
        self.edit_operations = copy.deepcopy(operations)
        self.refresh()

    def auto_retouch(self):
        """Detect, analyze and retouch automatically without face selection."""
        if self.original_preview is None:
            messagebox.showwarning("No Photo", "Pehle photo open kijiye.")
            return

        def worker():
            if not self.faces:
                self.faces = self._find_faces(self.original_preview)
            if not self.faces:
                raise RuntimeError("Photo mein verified human face nahi mila.")

            for face in self.faces:
                face["enabled"] = True
            if self.selected_face is None:
                self.selected_face = 0

            self._push_history()
            amount = self.intensity.get() / 100.0

            values = np.array(
                [face.get("brightness", 0.0) for face in self.faces],
                dtype=np.float32
            )
            median = float(np.median(values))
            spread = max(8.0, float(np.std(values)) * 0.55)
            threshold = median - spread
            dark_indices = [
                i for i, value in enumerate(values)
                if value < threshold
            ]

            all_indices = list(range(len(self.faces)))
            image = self.result_preview.copy()

            if dark_indices:
                dark_amount = min(1.0, amount * 0.90)
                self.edit_operations.append({
                    "mode": "dark",
                    "indices": list(dark_indices),
                    "amount": dark_amount,
                })
                image = self._effect_image(
                    image, dark_indices, "dark", amount=dark_amount
                )

            for mode, stage_amount in (
                ("smooth", amount * min(0.44, decision.get("face_restore", 0.42))),
                ("glow", amount * 0.20),
                ("detail", amount * 0.44),
            ):
                stage_amount = max(0.05, min(1.0, stage_amount))
                self.edit_operations.append({
                    "mode": mode,
                    "indices": list(all_indices),
                    "amount": stage_amount,
                })
                image = self._effect_image(
                    image, all_indices, mode, amount=stage_amount
                )

            self.after(0, self.update_selected_ui)
            return image

        self._run_job("One Click Auto Retouch", worker)

    def run_selected(self, mode):
        if self.selected_face is None:
            messagebox.showwarning("No Face Selected", "Pehle face select kijiye.")
            return
        if not self.faces[self.selected_face].get("enabled", True):
            messagebox.showwarning("Face Deselected", "Current face deselected hai. Box par click karke select kijiye.")
            return

        def worker():
            self._push_history()
            amount = self.intensity.get() / 100.0
            self.edit_operations.append({
                "mode": mode,
                "indices": [self.selected_face],
                "amount": amount,
            })
            return self._effect_image(
                self.result_preview,
                [self.selected_face],
                mode,
                amount=amount
            )

        self._run_job(f"{mode.title()} — Selected Face", worker)

    def retouch_all(self):
        if not self.faces:
            messagebox.showwarning("No Faces", "Pehle Detect All Faces kijiye.")
            return

        def worker():
            self.history.append(self.result_preview.copy())
            self.operation_history.append(list(self.edit_operations))
            indices = self._enabled_indices()
            if not indices:
                raise RuntimeError("Koi face selected nahi hai.")
            amount = self.intensity.get() / 100.0
            for mode in ("dark", "smooth", "glow", "detail"):
                self.edit_operations.append({
                    "mode": mode,
                    "indices": list(indices),
                    "amount": amount,
                })
            image = self._effect_image(self.result_preview, indices, "dark", amount=amount)
            image = self._effect_image(image, indices, "smooth", amount=amount)
            image = self._effect_image(image, indices, "glow", amount=amount)
            image = self._effect_image(image, indices, "detail", amount=amount)
            return image

        self._run_job("Retouch All Faces", worker)

    def auto_dark_faces(self):
        if not self.faces:
            messagebox.showwarning("No Faces", "Pehle Detect All Faces kijiye.")
            return

        values = np.array([face.get("brightness", 0.0) for face in self.faces], dtype=np.float32)
        median = float(np.median(values))
        spread = max(8.0, float(np.std(values)) * 0.55)
        threshold = median - spread
        dark_indices = [i for i, value in enumerate(values) if value < threshold]
        if not dark_indices:
            darkest = int(np.argmin(values))
            # Only auto-correct a lone darkest face when it is meaningfully below the group.
            if median - float(values[darkest]) >= 7.0 or len(values) == 1:
                dark_indices = [darkest]
            else:
                messagebox.showinfo("Auto Dark Face", "Koi clearly dark face nahi mila.")
                return

        # Auto selection: only dark faces remain enabled.
        for i, face in enumerate(self.faces):
            face["enabled"] = i in dark_indices
        self.selected_face = dark_indices[0]
        self.update_selected_ui()
        self.refresh()

        def worker():
            self._push_history()
            amount = self.intensity.get() / 100.0
            self.edit_operations.append({"mode":"dark", "indices":list(dark_indices), "amount":amount})
            return self._effect_image(self.result_preview, dark_indices, "dark", amount=amount)

        self._run_job(f"Auto selected and fixed {len(dark_indices)} dark face(s)", worker)

    def undo(self):
        if self.busy:
            return
        if not self.history:
            self.status.set("Nothing to undo")
            return

        self.redo_history.append(self.result_preview.copy())
        self.redo_operation_history.append(copy.deepcopy(self.edit_operations))
        previous_image = self.history.pop()
        previous_operations = self.operation_history.pop() if self.operation_history else []
        self._restore_history_state(previous_image, previous_operations)
        self.status.set("Undo completed")

    def redo(self):
        if self.busy:
            return
        if not self.redo_history:
            self.status.set("Nothing to redo")
            return

        self.history.append(self.result_preview.copy())
        self.operation_history.append(copy.deepcopy(self.edit_operations))
        next_image = self.redo_history.pop()
        next_operations = self.redo_operation_history.pop() if self.redo_operation_history else []
        self._restore_history_state(next_image, next_operations)
        self.status.set("Redo completed")

    def reset(self):
        if self.busy:
            return
        if self.original_preview is not None:
            self.result_preview = self.original_preview.copy()
            self.history.clear()
            self.redo_history.clear()
            self.operation_history.clear()
            self.redo_operation_history.clear()
            self.edit_operations.clear()
            self.refresh()
            self.status.set("Reset")

    def start_batch_processing(self):
        if getattr(self, 'busy', False) or getattr(self, 'batch_running', False):
            self.status.set("Processing already running")
            return

        input_dir = filedialog.askdirectory(title="Select Input Photos Folder")
        if not input_dir:
            return
        output_dir = filedialog.askdirectory(title="Select Output Folder")
        if not output_dir:
            return

        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        files = sorted(
            p for p in Path(input_dir).iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )
        if not files:
            messagebox.showwarning("No Photos", "Selected folder mein image files nahi mili.")
            return

        confirmed = messagebox.askyesno(
            "Start Batch Processing",
            f"{len(files)} photos analyze aur auto-retouch hongi.\n\n"
            f"Output folder:\n{output_dir}\n\nStart karein?"
        )
        if not confirmed:
            return

        self.batch_running = True
        self.batch_total = len(files)
        self.batch_done = 0
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=max(1, len(files)))
        self.progress["value"] = 0
        self.status.set(f"Batch processing 0/{len(files)}")
        self.progress_text.set("Analyzing photos")

        amount = self.intensity.get() / 100.0

        def worker():
            success = 0
            failed = []
            for index, path in enumerate(files, start=1):
                try:
                    self._process_one_batch_photo(
                        path, Path(output_dir), amount
                    )
                    success += 1
                except Exception as exc:
                    failed.append(f"{path.name}: {exc}")

                self.after(
                    0,
                    lambda i=index, n=path.name: self._update_batch_progress(
                        i, len(files), n
                    )
                )

            self.after(
                0,
                lambda: self._finish_batch_processing(
                    success, failed, Path(output_dir)
                )
            )

        threading.Thread(target=worker, daemon=True).start()

    def _update_batch_progress(self, done, total, filename):
        self.batch_done = done
        self.progress["value"] = done
        self.status.set(f"Batch processing {done}/{total}")
        self.progress_text.set(filename)

    def _finish_batch_processing(self, success, failed, output_dir):
        self.batch_running = False
        self.progress.configure(mode="indeterminate")
        self.progress.stop()
        self.progress_text.set("")
        self.status.set(f"Batch complete: {success} saved, {len(failed)} failed")

        log_path = output_dir / "DreamStudio_Batch_Log.txt"
        lines = [
            "Dream Studio AI Batch Processing Log",
            f"Saved: {success}",
            f"Failed: {len(failed)}",
            "",
        ]
        lines.extend(failed or ["No errors."])
        log_path.write_text("\n".join(lines), encoding="utf-8")

        messagebox.showinfo(
            "Batch Complete",
            f"Saved: {success}\nFailed: {len(failed)}\n\n"
            f"Output:\n{output_dir}\n\n"
            f"Log:\n{log_path.name}"
        )

    def _process_one_batch_photo(self, input_path, output_dir, amount):
        opened = Image.open(input_path)
        exif = opened.getexif()
        icc = opened.info.get("icc_profile")
        full = ImageOps.exif_transpose(opened).convert("RGB")

        preview = full.copy()
        if max(preview.size) > PREVIEW_MAX:
            ratio = PREVIEW_MAX / max(preview.size)
            preview = preview.resize(
                (
                    max(1, int(preview.width * ratio)),
                    max(1, int(preview.height * ratio)),
                ),
                Image.Resampling.LANCZOS
            )

        report = self.ai_analyzer.analyze(preview)
        decision = self.decision_engine.decide(
            report, quality_mode=self.restore_quality_mode
        )
        faces = report.get("faces", [])
        image, _, _ = self.restore_engine.restore_global(full.copy(), decision)

        if faces:
            sx = full.width / preview.width
            sy = full.height / preview.height
            full_faces = []
            for face in faces:
                x1, y1, x2, y2 = face["box"]
                full_faces.append({
                    "box": (
                        int(x1 * sx), int(y1 * sy),
                        int(x2 * sx), int(y2 * sy),
                    ),
                    "brightness": face.get("brightness", 0.0),
                })

            dark_indices = list(report.get("dark_faces", []))
            all_indices = list(range(len(full_faces)))

            if dark_indices:
                image = self._effect_image(
                    image, dark_indices, "dark",
                    faces=full_faces,
                    amount=min(0.84, amount * decision.get("dark_face_strength", 0.78))
                )

            for mode, stage_amount in (
                ("smooth", amount * min(0.44, decision.get("face_restore", 0.42))),
                ("glow", amount * 0.20),
                ("detail", amount * 0.44),
            ):
                image = self._effect_image(
                    image, all_indices, mode,
                    faces=full_faces,
                    amount=max(0.05, min(1.0, stage_amount))
                )

        if decision.get("upscale_factor", 1) > 1:
            image = self.restore_engine.smart_upscale(
                image,
                factor=decision["upscale_factor"],
                max_dimension=7680,
            )

        suffix = input_path.suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            suffix = ".jpg"

        output_path = output_dir / f"{input_path.stem}_DreamAI{suffix}"
        save_kwargs = {}
        if exif:
            exif[274] = 1
            save_kwargs["exif"] = exif.tobytes()
        if icc:
            save_kwargs["icc_profile"] = icc

        if suffix in {".jpg", ".jpeg"}:
            image.save(
                output_path,
                quality=100,
                subsampling=0,
                optimize=False,
                progressive=False,
                **save_kwargs
            )
        elif suffix == ".png":
            image.save(output_path, compress_level=1, **save_kwargs)
        else:
            image.save(output_path, compression="tiff_lzw", **save_kwargs)

    def _full_resolution_faces(self):
        if not self.faces or self.original_full is None or self.original_preview is None:
            return []

        scale_x = self.original_full.width / self.original_preview.width
        scale_y = self.original_full.height / self.original_preview.height

        full_faces = []
        for face in self.faces:
            x1, y1, x2, y2 = face["box"]
            full_faces.append({
                "box": (
                    int(x1 * scale_x),
                    int(y1 * scale_y),
                    int(x2 * scale_x),
                    int(y2 * scale_y),
                ),
                "brightness": face.get("brightness", 0),
            })
        return full_faces

    def _render_full_resolution(self):
        if self.original_full is None:
            raise RuntimeError("Original photo available nahi hai.")

        image = self.original_full.copy()
        full_faces = self._full_resolution_faces()

        face_operations = [
            op for op in self.edit_operations
            if op.get("type") not in {"brush", "global"}
        ]
        if face_operations and not full_faces:
            raise RuntimeError("Full-resolution face boxes available nahi hain.")

        for operation in self.edit_operations:
            if operation.get("type") == "global":
                image = self._apply_global_correction(image, operation)
                continue
            if operation.get("type") == "brush":
                image = self._apply_brush_operation(
                    image, operation, self.original_full
                )
                continue

            valid_indices = [
                index for index in operation.get("indices", [])
                if 0 <= index < len(full_faces)
            ]
            if not valid_indices:
                continue

            image = self._effect_image(
                image,
                valid_indices,
                operation["mode"],
                faces=full_faces,
                amount=operation["amount"],
            )

        return image

    def save_result(self):
        if self.original_full is None:
            return

        path = filedialog.asksaveasfilename(
            initialfile=(
                f"{self.file_path.stem}_dreamstudio_max.jpg"
                if self.file_path else "dreamstudio_max.jpg"
            ),
            defaultextension=".jpg",
            filetypes=[
                ("Maximum Quality JPEG", "*.jpg"),
                ("Lossless PNG", "*.png"),
                ("Studio TIFF", "*.tif"),
            ]
        )
        if not path:
            return

        self.status.set("Rendering original full-resolution photo…")
        self.progress.start(10)
        self.update_idletasks()

        try:
            final_image = self._render_full_resolution()
            suffix = Path(path).suffix.lower()

            save_kwargs = {}
            if self.original_exif:
                save_kwargs["exif"] = self.original_exif
            if self.original_icc:
                save_kwargs["icc_profile"] = self.original_icc

            if suffix in (".jpg", ".jpeg"):
                # Quality 100 + 4:4:4 chroma stores substantially more data.
                final_image.convert("RGB").save(
                    path,
                    quality=100,
                    subsampling=0,
                    optimize=False,
                    progressive=False,
                    **save_kwargs,
                )
            elif suffix == ".png":
                # PNG is lossless; compression level changes size, not quality.
                final_image.save(
                    path,
                    compress_level=1,
                    **save_kwargs,
                )
            else:
                # TIFF with lossless LZW compression.
                final_image.save(
                    path,
                    compression="tiff_lzw",
                    **save_kwargs,
                )

            size_mb = Path(path).stat().st_size / (1024 * 1024)
            self.status.set(
                f"Full resolution saved: {final_image.width}×{final_image.height}px | "
                f"{size_mb:.1f} MB"
            )
            messagebox.showinfo(
                "Maximum Quality Saved",
                f"Original dimensions: {final_image.width} × {final_image.height}px\n"
                f"File size: {size_mb:.1f} MB\n\n"
                "Green/yellow face boxes final photo mein save nahi hue."
            )
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))
            self.status.set("Save failed")
        finally:
            self.progress.stop()


    def fit_to_screen(self):
        self.zoom_factor = 1.0
        self.zoom_percent.set(100)
        self.horizontal_position.set(50)
        self.vertical_position.set(50)
        self.pan_x = self.pan_y = 0
        self.refresh()
        self.status.set("After preview: Fit to screen")

    def zoom_100(self):
        if self.result_preview is None:
            return
        lw = max(1, self.after_label.winfo_width())
        lh = max(1, self.after_label.winfo_height())
        fit = min(
            lw / self.result_preview.width,
            lh / self.result_preview.height
        )
        self.zoom_factor = max(1.0, 1.0 / max(fit, 1e-6))
        self.zoom_percent.set(100)
        self.horizontal_position.set(50)
        self.vertical_position.set(50)
        self.refresh()
        self.status.set("After preview: Actual 100%")

    def set_zoom_percent(self, percent):
        percent = int(np.clip(percent, 100, 800))
        self.zoom_percent.set(percent)
        self.zoom_factor = percent / 100.0
        if self.zoom_factor <= 1.0:
            self.horizontal_position.set(50)
            self.vertical_position.set(50)
        self.refresh()
        self.status.set(f"After preview zoom: {percent}%")

    def on_zoom_slider(self, value):
        if self.result_preview is None:
            return
        percent = int(np.clip(float(value), 100, 800))
        self.zoom_percent.set(percent)
        self.zoom_factor = percent / 100.0
        if self.zoom_factor <= 1.0:
            self.horizontal_position.set(50)
            self.vertical_position.set(50)
        self.refresh()
        self.status.set(f"After preview zoom: {percent}%")

    def on_horizontal_slider(self, value):
        if self.result_preview is None:
            return
        position = float(np.clip(float(value), 0, 100))
        if self.zoom_factor <= 1.0:
            position = 50.0
        self.horizontal_position.set(int(position))
        self.refresh()
        self.status.set(f"After left/right: {position:.0f}%")

    def on_vertical_slider(self, value):
        if self.result_preview is None:
            return
        position = float(np.clip(float(value), 0, 100))
        if self.zoom_factor <= 1.0:
            position = 50.0
        self.vertical_position.set(int(position))
        self.refresh()
        self.status.set(f"After up/down: {position:.0f}%")

    def on_mouse_wheel(self, event):
        if self.result_preview is None:
            return
        direction = (
            1 if getattr(event, "delta", 0) > 0
            or getattr(event, "num", 0) == 4 else -1
        )
        current = max(100, int(self.zoom_factor * 100))
        target = int(np.clip(
            current * (1.18 if direction > 0 else 1 / 1.18),
            100, 800
        ))
        self.zoom_percent.set(target)
        self.zoom_factor = target / 100.0
        if self.zoom_factor <= 1.0:
            self.horizontal_position.set(50)
            self.vertical_position.set(50)
        self.refresh()
        self.status.set(f"After preview zoom: {target}%")

    def start_pan(self, event):
        self.pan_start = (
            event.x,
            event.y,
            self.horizontal_position.get(),
            self.vertical_position.get(),
        )

    def do_pan(self, event):
        if not self.pan_start or self.zoom_factor <= 1.0:
            return

        sx, sy, start_h, start_v = self.pan_start
        lw = max(1, self.after_label.winfo_width())
        lh = max(1, self.after_label.winfo_height())

        # Dragging photo right reveals the left side, hence the minus sign.
        new_h = start_h - ((event.x - sx) / lw) * 100.0
        new_v = start_v - ((event.y - sy) / lh) * 100.0

        self.horizontal_position.set(int(np.clip(new_h, 0, 100)))
        self.vertical_position.set(int(np.clip(new_v, 0, 100)))
        self.refresh()

    def _show(self, label, image, before, zoomed=False):
        if image is None:
            return

        label.update_idletasks()
        lw = max(80, label.winfo_width())
        lh = max(80, label.winfo_height())

        # Fixed viewport. Zoom changes only pixels inside this canvas.
        viewport = Image.new("RGB", (lw, lh), "#070a0f")

        base_fit = min(lw / image.width, lh / image.height)
        scale = base_fit * (self.zoom_factor if zoomed else 1.0)
        dw = max(1, int(image.width * scale))
        dh = max(1, int(image.height * scale))
        rendered = image.resize((dw, dh), Image.Resampling.LANCZOS)

        crop_left = 0
        crop_top = 0
        offset_x = 0
        offset_y = 0

        if zoomed and (dw > lw or dh > lh):
            overflow_x = max(0, dw - lw)
            overflow_y = max(0, dh - lh)

            horizontal = float(
                np.clip(self.horizontal_position.get(), 0, 100)
            ) / 100.0
            vertical = float(
                np.clip(self.vertical_position.get(), 0, 100)
            ) / 100.0

            crop_left = int(round(overflow_x * horizontal))
            crop_top = int(round(overflow_y * vertical))

            visible = rendered.crop((
                crop_left,
                crop_top,
                min(dw, crop_left + lw),
                min(dh, crop_top + lh),
            ))

            offset_x = max(0, (lw - visible.width) // 2)
            offset_y = max(0, (lh - visible.height) // 2)
            viewport.paste(visible, (offset_x, offset_y))
        else:
            offset_x = max(0, (lw - dw) // 2)
            offset_y = max(0, (lh - dh) // 2)
            viewport.paste(rendered, (offset_x, offset_y))

        if zoomed:
            self.display_transform = {
                "scale": scale,
                "crop_left": crop_left,
                "crop_top": crop_top,
                "offset_x": offset_x,
                "offset_y": offset_y,
            }

        if (
            zoomed
            and not before
            and self.brush_mode.get() != "select"
            and self.brush_cursor is not None
        ):
            draw = ImageDraw.Draw(viewport)
            cursor_x, cursor_y = self.brush_cursor
            radius = max(
                4,
                int((self.brush_size.get() * scale) / 2)
            )
            color = {
                "dark": (255, 205, 35),
                "retouch": (50, 220, 120),
                "erase": (255, 75, 75),
            }.get(self.brush_mode.get(), (255, 255, 255))

            draw.ellipse(
                (
                    cursor_x - radius,
                    cursor_y - radius,
                    cursor_x + radius,
                    cursor_y + radius,
                ),
                outline=color,
                width=2
            )

            feather_radius = int(
                radius * (
                    1.0
                    + self.brush_feather.get() / 100.0 * 0.45
                )
            )
            draw.ellipse(
                (
                    cursor_x - feather_radius,
                    cursor_y - feather_radius,
                    cursor_x + feather_radius,
                    cursor_y + feather_radius,
                ),
                outline=(180, 180, 180),
                width=1
            )

        photo = ImageTk.PhotoImage(viewport)

        # Canvas image items never affect widget requested size.
        label.delete("preview_image")
        label.delete("placeholder")
        label.create_image(
            0, 0,
            image=photo,
            anchor="nw",
            tags=("preview_image",)
        )

        if before:
            self.before_tk = photo
        else:
            self.after_tk = photo

    def refresh(self):
        if self.original_preview is None or self.result_preview is None:
            return

        self._show(
            self.before_label,
            self.original_preview,
            before=True,
            zoomed=False
        )

        after_preview = self.result_preview
        if self.faces:
            after_preview = self.draw_face_boxes(after_preview)

        self._show(
            self.after_label,
            after_preview,
            before=False,
            zoomed=True
        )



if __name__ == "__main__":
    App().mainloop()
