import json
import math
import random
import csv
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

try:
    import open3d as o3d
except ImportError:
    o3d = None

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None


class CV2Open3DRailRenderer:
    """
    Render rail point cloud with green->red wear gradient.
    Pipeline:
      raw points -> Open3D preprocess (optional) -> OpenCV pseudo-3D projection.
    """

    def __init__(self, warning_threshold=3.0, critical_threshold=5.0):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def set_thresholds(self, warning_mm, critical_mm):
        self.warning_threshold = float(warning_mm)
        self.critical_threshold = float(critical_mm)

    def preprocess_points_open3d(self, points):
        if o3d is None or not points:
            return points

        pts_np = np.array(points, dtype=np.float64)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_np)
        pcd = pcd.voxel_down_sample(voxel_size=0.01)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.8)
        return np.asarray(pcd.points).tolist()

    def _normalize_severity(self, wear):
        wear = max(0.0, float(wear))
        if self.critical_threshold <= 0:
            return min(1.0, wear)
        return min(1.0, wear / self.critical_threshold)

    def _severity_to_bgr(self, severity):
        # 0.0 => green, 1.0 => red
        r = int(255 * severity)
        g = int(255 * (1.0 - severity))
        b = 30
        return (b, g, r)

    def render_frame(self, points, wear_values, width, height, metadata=None):
        if cv2 is None or np is None:
            return None
        if width <= 0 or height <= 0:
            width, height = 640, 360
        metadata = metadata or {}

        scene = np.full((height, width, 3), 245, dtype=np.uint8)
        self._draw_track_background(scene)
        if not points:
            cv2.putText(
                scene,
                "No point cloud data",
                (max(20, width // 3), max(28, height // 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (120, 120, 120),
                2,
                cv2.LINE_AA,
            )
            return scene

        processed = self.preprocess_points_open3d(points)
        if not processed:
            return scene

        pts = np.array(processed, dtype=np.float32)
        wear_arr = self._build_wear_array(wear_values, len(pts))
        projected = self._project_points(pts, width, height, metadata)

        z_order = np.argsort(projected[:, 2])
        for idx in z_order:
            x2d, y2d, depth = projected[idx]
            if depth <= 0:
                continue
            px, py = int(x2d), int(y2d)
            if px < 0 or py < 0 or px >= width or py >= height:
                continue
            severity = self._normalize_severity(wear_arr[idx])
            color = self._severity_to_bgr(severity)
            radius = 1 if severity < 0.7 else 2
            cv2.circle(scene, (px, py), radius, color, -1, cv2.LINE_AA)

        cv2.putText(
            scene,
            "Wear Gradient: Green(low) -> Red(high)",
            (20, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (45, 45, 45),
            1,
            cv2.LINE_AA,
        )
        return scene

    def _build_wear_array(self, wear_values, n):
        if not wear_values:
            base = np.linspace(0.3, self.warning_threshold * 0.8, n, dtype=np.float32)
            return base
        arr = np.array(wear_values, dtype=np.float32)
        if len(arr) == n:
            return arr
        src_idx = np.linspace(0, len(arr) - 1, len(arr))
        dst_idx = np.linspace(0, len(arr) - 1, n)
        return np.interp(dst_idx, src_idx, arr).astype(np.float32)

    def _draw_track_background(self, scene):
        h, w = scene.shape[:2]
        center_x = w // 2
        y_top = int(h * 0.16)
        y_bottom = int(h * 0.90)
        rail_gap_top = int(w * 0.08)
        rail_gap_bottom = int(w * 0.22)
        left_top = center_x - rail_gap_top
        right_top = center_x + rail_gap_top
        left_bottom = center_x - rail_gap_bottom
        right_bottom = center_x + rail_gap_bottom

        cv2.line(scene, (left_top, y_top), (left_bottom, y_bottom), (110, 110, 110), 3, cv2.LINE_AA)
        cv2.line(scene, (right_top, y_top), (right_bottom, y_bottom), (110, 110, 110), 3, cv2.LINE_AA)
        for i in range(14):
            t = i / 13 if 13 else 0.0
            y = int(y_top + t * (y_bottom - y_top))
            x_l = int(left_top + t * (left_bottom - left_top))
            x_r = int(right_top + t * (right_bottom - right_top))
            cv2.line(scene, (x_l, y), (x_r, y), (170, 170, 170), 2, cv2.LINE_AA)

    def _project_points(self, pts, width, height, metadata):
        yaw = float(metadata.get("yaw_deg", -25.0)) * math.pi / 180.0
        pitch = float(metadata.get("pitch_deg", 20.0)) * math.pi / 180.0
        zoom = float(metadata.get("zoom", 1.25))

        rot_y = np.array(
            [[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]],
            dtype=np.float32,
        )
        rot_x = np.array(
            [[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]],
            dtype=np.float32,
        )
        rot = rot_x @ rot_y
        centered = pts - np.mean(pts, axis=0, keepdims=True)
        transformed = centered @ rot.T
        transformed[:, 2] += 3.2

        f = min(width, height) * zoom
        x2d = (transformed[:, 0] / transformed[:, 2]) * f + width * 0.52
        y2d = (transformed[:, 1] / transformed[:, 2]) * f + height * 0.56
        return np.stack([x2d, y2d, transformed[:, 2]], axis=1)


class RailInspectionDashboard(tk.Tk):
    """Rail inspection GUI template for algorithm integration."""

    def __init__(self):
        super().__init__()
        self.title("Rail Inspection Dashboard v1.0")
        self.geometry("1200x760")
        self.minsize(1000, 680)

        self.warning_threshold = 3.0
        self.critical_threshold = 5.0
        self.distances = []
        self.wear_values = []
        self.latest_detection = {}
        self.point_cloud_renderer = None
        self.virtual_renderer = CV2Open3DRailRenderer(
            warning_threshold=self.warning_threshold,
            critical_threshold=self.critical_threshold,
        )
        self._pc_photo = None
        self.export_callback = None

        self._build_menu()
        self._build_layout()
        self._draw_empty_point_cloud()
        self._draw_trend_chart()

    # -----------------------------
    # Public integration APIs
    # -----------------------------
    def set_point_cloud_renderer(self, renderer_func):
        """
        Inject custom 3D renderer callback.
        Signature suggestion: renderer_func(canvas_widget, points, metadata)
        """
        self.point_cloud_renderer = renderer_func

    def update_point_cloud(self, points, metadata=None, wear_values=None):
        """
        Update point cloud area.
        - points: list of tuples, e.g. [(x, y, z), ...]
        - metadata: optional dict for renderer settings/camera pose
        - wear_values: per-point wear or series to map severity color
        """
        if self.point_cloud_renderer:
            self.point_cloud_renderer(
                self.point_cloud_canvas,
                points,
                metadata or {},
                wear_values if wear_values is not None else self.wear_values,
            )
            self.pc_status_var.set(f"Point cloud updated: {len(points)} points")
            return

        self._draw_point_cloud_with_cv2_open3d(
            points,
            wear_values if wear_values is not None else self.wear_values,
            metadata or {},
        )
        o3d_state = "ON" if o3d is not None else "OFF"
        self.pc_status_var.set(
            f"Point cloud updated: {len(points)} points | Gradient: Green->Red | Open3D preprocess: {o3d_state}"
        )

    def update_measurements(self, distances, wear_values):
        """
        Replace full measurement series and refresh trend chart.
        """
        if len(distances) != len(wear_values):
            raise ValueError("distances and wear_values must have the same length")
        self.distances = list(distances)
        self.wear_values = list(wear_values)
        self._draw_trend_chart()
        self._refresh_latest_if_needed()

    def append_measurement(self, distance, wear):
        """
        Append one measurement and refresh chart + latest detection panel.
        """
        self.distances.append(float(distance))
        self.wear_values.append(float(wear))
        self._draw_trend_chart()
        self.update_detection_result(
            location=f"Mileage {float(distance):.1f}",
            wear=float(wear),
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    def set_thresholds(self, warning_mm, critical_mm):
        """
        Update warning and critical thresholds in mm.
        """
        if warning_mm >= critical_mm:
            raise ValueError("warning threshold must be less than critical threshold")
        self.warning_threshold = float(warning_mm)
        self.critical_threshold = float(critical_mm)
        self.virtual_renderer.set_thresholds(self.warning_threshold, self.critical_threshold)
        self._draw_trend_chart()
        self.threshold_var.set(
            f"Warning: {self.warning_threshold:.2f} mm | Critical: {self.critical_threshold:.2f} mm"
        )

    def update_detection_result(self, location, wear, timestamp=None):
        """
        Update latest detection card and add alert log if threshold is exceeded.
        """
        timestamp = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        wear = float(wear)

        level = "NORMAL"
        if wear >= self.critical_threshold:
            level = "CRITICAL"
        elif wear >= self.warning_threshold:
            level = "WARNING"

        self.latest_detection = {
            "level": level,
            "wear_mm": wear,
            "location": location,
            "timestamp": timestamp,
        }

        self.latest_title_var.set(f"{level}: {wear:.2f} mm wear detected")
        self.latest_detail_var.set(
            f"Location: {location}\nTime: {timestamp}\nThresholds: "
            f"{self.warning_threshold:.2f}/{self.critical_threshold:.2f} mm"
        )

        if level in ("WARNING", "CRITICAL"):
            self.alert_listbox.insert(
                0, f"[{timestamp}] {level} at {location} | wear={wear:.2f} mm"
            )

    def register_export_callback(self, callback):
        """
        Set report export callback.
        Signature suggestion: callback(state_dict, output_path) -> None
        """
        self.export_callback = callback

    def get_current_state(self):
        return {
            "thresholds": {
                "warning_mm": self.warning_threshold,
                "critical_mm": self.critical_threshold,
            },
            "measurements": {
                "distance": self.distances,
                "wear_mm": self.wear_values,
            },
            "latest_detection": self.latest_detection,
        }

    def load_csv_scan_file(self, csv_path):
        """
        Load scanner raw-data CSV, compute wear result, and update all panels.
        Expected columns (flexible names):
          x, y, z, distance(optional), wear(optional)
        """
        rows = self._read_csv_rows(csv_path)
        points, distances, wears = self._extract_scan_series(rows)
        if len(points) < 2:
            raise ValueError("CSV data is insufficient. At least 2 rows are required.")

        self.update_measurements(distances, wears)
        self.update_point_cloud(points, metadata={"yaw_deg": -28, "pitch_deg": 18, "zoom": 1.3}, wear_values=wears)
        self.update_detection_result(
            location=f"CSV import ({Path(csv_path).name})",
            wear=max(wears),
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.pc_status_var.set(f"CSV loaded: {Path(csv_path).name} | points: {len(points)}")

    # -----------------------------
    # UI builders
    # -----------------------------
    def _build_menu(self):
        menu_bar = tk.Menu(self)
        file_menu = tk.Menu(menu_bar, tearoff=0)
        file_menu.add_command(label="載入 CSV 掃描資料...", command=self._on_load_csv)
        file_menu.add_separator()
        file_menu.add_command(label="匯出報告(JSON)", command=self._on_export_report)
        file_menu.add_separator()
        file_menu.add_command(label="離開", command=self.destroy)
        menu_bar.add_cascade(label="檔案", menu=file_menu)

        tools_menu = tk.Menu(menu_bar, tearoff=0)
        tools_menu.add_command(label="載入示範資料流", command=self._start_demo_stream)
        menu_bar.add_cascade(label="工具", menu=tools_menu)

        self.config(menu=menu_bar)

    def _build_layout(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill="both", expand=True)

        main.columnconfigure(0, weight=7)
        main.columnconfigure(1, weight=3)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(0, weight=6)
        left.rowconfigure(1, weight=4)
        left.columnconfigure(0, weight=1)

        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        # Point cloud panel
        pc_panel = ttk.LabelFrame(left, text="連續輪廓渲染 (3D 點雲軌道地貌)")
        pc_panel.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        pc_panel.rowconfigure(0, weight=1)
        pc_panel.columnconfigure(0, weight=1)

        self.point_cloud_canvas = tk.Canvas(pc_panel, bg="#f5f7fa", highlightthickness=0)
        self.point_cloud_canvas.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.pc_status_var = tk.StringVar(value="Waiting for point cloud stream...")
        ttk.Label(pc_panel, textvariable=self.pc_status_var).grid(
            row=1, column=0, sticky="w", padx=8, pady=(0, 8)
        )

        # Trend panel
        trend_panel = ttk.LabelFrame(left, text="磨耗趨勢圖 (AW)")
        trend_panel.grid(row=1, column=0, sticky="nsew")
        trend_panel.rowconfigure(0, weight=1)
        trend_panel.columnconfigure(0, weight=1)

        self.chart_canvas = tk.Canvas(trend_panel, bg="white", highlightthickness=0)
        self.chart_canvas.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.chart_canvas.bind("<Configure>", lambda _e: self._draw_trend_chart())

        # Right control and status cards
        threshold_card = ttk.LabelFrame(right, text="自動化預警機制")
        threshold_card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(threshold_card, text="Warning Threshold (mm)").grid(row=0, column=0, sticky="w", padx=8, pady=4)
        ttk.Label(threshold_card, text="Critical Threshold (mm)").grid(row=0, column=1, sticky="w", padx=8, pady=4)

        self.warning_entry = ttk.Entry(threshold_card, width=12)
        self.warning_entry.insert(0, str(self.warning_threshold))
        self.warning_entry.grid(row=1, column=0, padx=8, pady=(0, 6))

        self.critical_entry = ttk.Entry(threshold_card, width=12)
        self.critical_entry.insert(0, str(self.critical_threshold))
        self.critical_entry.grid(row=1, column=1, padx=8, pady=(0, 6))

        ttk.Button(threshold_card, text="Apply Thresholds", command=self._on_apply_threshold).grid(
            row=2, column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 8)
        )
        self.threshold_var = tk.StringVar(
            value=f"Warning: {self.warning_threshold:.2f} mm | Critical: {self.critical_threshold:.2f} mm"
        )
        ttk.Label(threshold_card, textvariable=self.threshold_var).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 8)
        )

        latest_card = ttk.LabelFrame(right, text="最新檢測結果")
        latest_card.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.latest_title_var = tk.StringVar(value="No detection yet")
        self.latest_detail_var = tk.StringVar(value="Location: -\nTime: -\nThresholds: -")
        ttk.Label(latest_card, textvariable=self.latest_title_var, foreground="#b42318").grid(
            row=0, column=0, sticky="w", padx=8, pady=(8, 4)
        )
        ttk.Label(latest_card, textvariable=self.latest_detail_var).grid(
            row=1, column=0, sticky="w", padx=8, pady=(0, 8)
        )

        log_card = ttk.LabelFrame(right, text="預警事件記錄")
        log_card.grid(row=2, column=0, sticky="nsew", pady=(0, 8))
        right.rowconfigure(2, weight=1)
        self.alert_listbox = tk.Listbox(log_card, height=12)
        self.alert_listbox.pack(fill="both", expand=True, padx=8, pady=8)

        action_card = ttk.LabelFrame(right, text="檢測報告導出")
        action_card.grid(row=3, column=0, sticky="ew")
        ttk.Button(action_card, text="Export Report (JSON)", command=self._on_export_report).pack(
            fill="x", padx=8, pady=8
        )

    # -----------------------------
    # Internal drawing and handlers
    # -----------------------------
    def _read_csv_rows(self, csv_path):
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError("CSV has no header.")
            field_map = {name.strip().lower(): name for name in reader.fieldnames if name}
            if not field_map:
                raise ValueError("CSV header is empty.")
            return list(reader)

    def _pick_field(self, row, aliases, required=False, default=None):
        lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
        for alias in aliases:
            if alias in lower_map:
                return lower_map[alias]
        if required:
            raise ValueError(f"Missing required CSV column. expected one of: {aliases}")
        return default

    def _extract_scan_series(self, rows):
        points = []
        distances = []
        wears = []
        if not rows:
            return points, distances, wears

        for i, row in enumerate(rows):
            x_raw = self._pick_field(row, ["x", "coord_x", "pos_x"], required=True)
            y_raw = self._pick_field(row, ["y", "coord_y", "pos_y"], required=True)
            z_raw = self._pick_field(row, ["z", "coord_z", "pos_z", "height"], required=True)
            d_raw = self._pick_field(row, ["distance", "dist", "mileage", "chainage"], required=False)
            wear_raw = self._pick_field(row, ["wear", "aw", "wear_mm", "loss", "abrasion"], required=False)

            x = float(x_raw)
            y = float(y_raw)
            z = float(z_raw)
            points.append((x, y, z))

            if d_raw is None or d_raw == "":
                distances.append(float(i))
            else:
                distances.append(float(d_raw))

            if wear_raw is None or wear_raw == "":
                # Fallback wear estimate from vertical deviation (raw data only has xyz)
                wears.append(abs(z))
            else:
                wears.append(float(wear_raw))

        # Convert fallback abs(z) into mm-like relative wear scale
        if wears and max(wears) <= 1.0:
            z_min = min(wears)
            z_max = max(wears)
            span = (z_max - z_min) if (z_max - z_min) > 1e-9 else 1.0
            wears = [((w - z_min) / span) * self.critical_threshold for w in wears]

        return points, distances, wears

    def _draw_empty_point_cloud(self):
        c = self.point_cloud_canvas
        c.delete("all")
        w = max(c.winfo_width(), 300)
        h = max(c.winfo_height(), 220)
        c.create_rectangle(20, 20, w - 20, h - 20, outline="#d0d5dd", width=2)
        c.create_text(
            w / 2,
            h / 2,
            text="3D Rail Point Cloud Area\nOpenCV + Open3D pipeline",
            fill="#667085",
            font=("Segoe UI", 11),
            justify="center",
        )

    def _draw_point_cloud_with_cv2_open3d(self, points, wear_values, metadata):
        c = self.point_cloud_canvas
        w = max(c.winfo_width(), 300)
        h = max(c.winfo_height(), 220)
        frame = self.virtual_renderer.render_frame(points, wear_values, w, h, metadata)

        if frame is None or Image is None or ImageTk is None:
            # Fallback to pure Tk draw when cv2/PIL is unavailable
            c.delete("all")
            c.create_rectangle(18, 18, w - 18, h - 18, outline="#d0d5dd", width=2)
            c.create_text(
                w / 2,
                h / 2 - 16,
                text="Missing dependency for OpenCV/Open3D render.",
                fill="#667085",
            )
            c.create_text(
                w / 2,
                h / 2 + 12,
                text="Install: pip install opencv-python open3d pillow numpy",
                fill="#667085",
            )
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        self._pc_photo = ImageTk.PhotoImage(image=image)
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._pc_photo)

    def _draw_trend_chart(self):
        c = self.chart_canvas
        c.delete("all")
        w = max(c.winfo_width(), 420)
        h = max(c.winfo_height(), 220)

        margin_left = 50
        margin_right = 16
        margin_top = 20
        margin_bottom = 35
        x0, y0 = margin_left, margin_top
        x1, y1 = w - margin_right, h - margin_bottom

        c.create_rectangle(x0, y0, x1, y1, outline="#d0d5dd")
        c.create_text(x0, y1 + 20, text="Distance", anchor="w", fill="#475467")
        c.create_text(12, y0, text="Wear (AW)", anchor="nw", fill="#475467")

        max_wear_data = max(self.wear_values) if self.wear_values else 0
        y_max = max(self.critical_threshold * 1.2, max_wear_data * 1.1, 1.0)

        def y_to_px(val):
            return y1 - (val / y_max) * (y1 - y0)

        # Threshold lines
        warn_y = y_to_px(self.warning_threshold)
        crit_y = y_to_px(self.critical_threshold)
        c.create_line(x0, warn_y, x1, warn_y, fill="#f79009", dash=(4, 3), width=2)
        c.create_line(x0, crit_y, x1, crit_y, fill="#d92d20", dash=(4, 3), width=2)
        c.create_text(x1 - 4, warn_y - 8, text=f"{self.warning_threshold:.1f}mm Threshold", anchor="ne", fill="#b54708")
        c.create_text(x1 - 4, crit_y - 8, text=f"{self.critical_threshold:.1f}mm Threshold", anchor="ne", fill="#b42318")

        # Data series
        if len(self.distances) >= 2:
            d_min = min(self.distances)
            d_max = max(self.distances)
            d_span = (d_max - d_min) or 1.0

            def x_to_px(distance):
                return x0 + ((distance - d_min) / d_span) * (x1 - x0)

            points = []
            for d, wear in zip(self.distances, self.wear_values):
                points.extend((x_to_px(d), y_to_px(wear)))

            c.create_line(*points, fill="#1570ef", width=2, smooth=True)

            # Highlight highest point
            idx = max(range(len(self.wear_values)), key=lambda i: self.wear_values[i])
            peak_x = x_to_px(self.distances[idx])
            peak_y = y_to_px(self.wear_values[idx])
            c.create_oval(peak_x - 4, peak_y - 4, peak_x + 4, peak_y + 4, fill="#d92d20", outline="")

    def _refresh_latest_if_needed(self):
        if self.distances and self.wear_values:
            self.update_detection_result(
                location=f"Mileage {self.distances[-1]:.1f}",
                wear=self.wear_values[-1],
            )

    def _on_apply_threshold(self):
        try:
            warning = float(self.warning_entry.get())
            critical = float(self.critical_entry.get())
            self.set_thresholds(warning, critical)
            self._refresh_latest_if_needed()
        except Exception as exc:
            messagebox.showerror("Threshold error", str(exc))

    def _on_load_csv(self):
        csv_path = filedialog.askopenfilename(
            title="選擇探頭掃描 CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not csv_path:
            return
        try:
            self.load_csv_scan_file(csv_path)
            messagebox.showinfo("CSV 載入完成", f"已成功載入：\n{csv_path}")
        except Exception as exc:
            messagebox.showerror("CSV 載入失敗", str(exc))

    def _start_demo_stream(self):
        demo_stream(self)

    def _on_export_report(self):
        file_path = filedialog.asksaveasfilename(
            title="Export inspection report",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
        )
        if not file_path:
            return

        state = self.get_current_state()
        output_path = Path(file_path)
        try:
            if self.export_callback:
                self.export_callback(state, output_path)
            else:
                with output_path.open("w", encoding="utf-8") as f:
                    json.dump(state, f, ensure_ascii=False, indent=2)
            messagebox.showinfo("Export complete", f"Report saved:\n{output_path}")
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc))


def generate_fake_point_cloud(n_points=1200):
    points = []
    for i in range(n_points):
        x = i * 0.015
        y = math.sin(i * 0.05) * 0.55 + random.uniform(-0.15, 0.15)
        z = math.cos(i * 0.02) * 0.15 + random.uniform(-0.08, 0.08)
        points.append((x, y, z))
    return points


def generate_fake_wear(points_len, base=1.1, critical_spike=False):
    wears = []
    for i in range(points_len):
        wear = base + abs(math.sin(i * 0.02)) * 2.2 + random.uniform(-0.15, 0.2)
        if critical_spike and i % 55 == 0:
            wear += random.uniform(1.7, 2.6)
        wears.append(max(0.0, wear))
    return wears


def demo_stream(app: RailInspectionDashboard, step=0):
    # Demo stream to simulate live algorithm/measurement updates
    distance = step * 5.0
    wear = 0.6 + abs(math.sin(step * 0.18)) * 2.2 + random.uniform(-0.2, 0.2)
    if step % 23 == 0:
        wear += random.uniform(1.8, 2.8)

    app.append_measurement(distance, max(0.0, wear))

    if step % 4 == 0:
        cloud = generate_fake_point_cloud(1800)
        per_point_wear = generate_fake_wear(len(cloud), critical_spike=(step % 12 == 0))
        app.update_point_cloud(cloud, metadata={"yaw_deg": -28, "pitch_deg": 18, "zoom": 1.3}, wear_values=per_point_wear)

    app.after(800, lambda: demo_stream(app, step + 1))


if __name__ == "__main__":
    dashboard = RailInspectionDashboard()
    dashboard.mainloop()
