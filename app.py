"""Desktop interface for the fruit inspection models."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from config import SUPPORTED_FORMATS
from functions.decision_system import make_decision
from functions.recommendation import generate_recommendation
from main import main as inspect_image


COLORS = {
    "background": "#f4f6f8",
    "panel": "#ffffff",
    "text": "#19232d",
    "muted": "#66727d",
    "blue": "#1677ff",
    "line": "#dce2e8",
}

FRUIT_NAMES = {
    "orange": "Jeruk",
    "avocado": "Alpukat",
    "watermelon": "Semangka",
    "unknown": "Tidak diketahui",
}

CONDITION_NAMES = {
    "matang": "Matang",
    "tidak_matang": "Belum matang",
    "busuk": "Busuk",
    "unknown": "Tidak diketahui",
}

CONDITION_COLORS = {
    "matang": "#25834a",
    "tidak_matang": "#c68520",
    "busuk": "#bd3434",
    "unknown": "#6c747c",
}


class FruitInspectionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Pemeriksaan Buah")
        self.root.geometry("1180x820")
        self.root.minsize(850, 700)
        self.root.configure(bg=COLORS["background"])

        self.image_path: Path | None = None
        self.source_image: Image.Image | None = None
        self.detections: list[dict] = []
        self.results: list[dict] = []
        self.selected_index = 0
        self.preview_photo = None
        self.camera = None
        self.camera_window = None
        self.camera_label = None
        self.camera_after_id = None

        self._configure_styles()
        self._build_layout()
        self.root.bind("<Configure>", self._on_resize)

    def _configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=COLORS["background"])
        style.configure("Panel.TFrame", background=COLORS["panel"])
        style.configure(
            "TLabel", background=COLORS["panel"], foreground=COLORS["text"],
            font=("Segoe UI", 10),
        )
        style.configure(
            "Title.TLabel", background=COLORS["background"],
            foreground=COLORS["text"], font=("Segoe UI", 22, "bold"),
        )
        style.configure(
            "Muted.TLabel", background=COLORS["panel"],
            foreground=COLORS["muted"], font=("Segoe UI", 10),
        )
        style.configure(
            "Section.TLabel", background=COLORS["panel"],
            foreground=COLORS["text"], font=("Segoe UI", 15, "bold"),
        )
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
        style.configure(
            "Accent.TButton", background=COLORS["blue"], foreground="white",
            font=("Segoe UI", 10, "bold"),
        )
        style.map("Accent.TButton", background=[("active", "#0863de")])

    def _build_layout(self):
        outer = ttk.Frame(self.root, padding=(24, 20))
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 16))
        ttk.Label(header, text="Pemeriksaan Buah", style="Title.TLabel").pack(side="left")
        ttk.Label(
            header, text="Pilih foto atau ambil gambar, lalu periksa setiap buah.",
            background=COLORS["background"], foreground=COLORS["muted"],
            font=("Segoe UI", 10),
        ).pack(side="left", padx=(16, 0), pady=(9, 0))

        content = ttk.Frame(outer)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=7, uniform="columns")
        content.columnconfigure(1, weight=4, uniform="columns")
        content.rowconfigure(0, weight=1)

        image_panel = ttk.Frame(content, style="Panel.TFrame", padding=16)
        image_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        image_panel.rowconfigure(1, weight=1)
        image_panel.columnconfigure(0, weight=1)

        controls = ttk.Frame(image_panel, style="Panel.TFrame")
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ttk.Button(controls, text="Pilih Gambar", command=self.choose_image).pack(side="left")
        ttk.Button(controls, text="Kamera", command=self.open_camera).pack(side="left", padx=8)
        self.calculate_button = ttk.Button(
            controls, text="Hitung / Periksa", style="Accent.TButton",
            command=self.calculate,
        )
        self.calculate_button.pack(side="right")

        self.image_view = tk.Label(
            image_panel, text="Pilih gambar buah untuk memulai",
            bg="#edf0f3", fg=COLORS["muted"], font=("Segoe UI", 13),
            compound="center", anchor="center",
        )
        self.image_view.grid(row=1, column=0, sticky="nsew")

        self.image_caption = ttk.Label(
            image_panel, text="Belum ada gambar dipilih", style="Muted.TLabel",
        )
        self.image_caption.grid(row=2, column=0, sticky="w", pady=(10, 0))

        result_panel = ttk.Frame(content, style="Panel.TFrame", padding=20)
        result_panel.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        result_panel.columnconfigure(0, weight=1)

        ttk.Label(result_panel, text="Hasil Pemeriksaan", style="Section.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.count_label = ttk.Label(result_panel, text="Belum ada hasil", style="Muted.TLabel")
        self.count_label.grid(row=1, column=0, sticky="w", pady=(4, 16))

        navigator = ttk.Frame(result_panel, style="Panel.TFrame")
        navigator.grid(row=2, column=0, sticky="ew", pady=(0, 18))
        navigator.columnconfigure(1, weight=1)
        self.previous_button = ttk.Button(navigator, text="← Sebelumnya", command=self.previous_result)
        self.previous_button.grid(row=0, column=0, sticky="w")
        self.position_label = ttk.Label(navigator, text="— / —", anchor="center")
        self.position_label.grid(row=0, column=1, sticky="ew", padx=8)
        self.next_button = ttk.Button(navigator, text="Berikutnya →", command=self.next_result)
        self.next_button.grid(row=0, column=2, sticky="e")
        self.previous_button.configure(state="disabled")
        self.next_button.configure(state="disabled")

        self.detail_labels = {}
        fields = [
            ("fruit", "Jenis Buah"),
            ("condition", "Kondisi Buah"),
            ("fruit_confidence", "Keyakinan Jenis"),
            ("condition_confidence", "Keyakinan Kondisi"),
            ("decision", "Rekomendasi"),
            ("diskon", "Diskon"),
            ("discount_action", "Tindakan Diskon"),
        ]
        result_panel.columnconfigure(1, weight=1)
        for row, (key, title) in enumerate(fields, start=3):
            ttk.Label(result_panel, text=title, style="Muted.TLabel").grid(
                row=row, column=0, sticky="w", pady=(4, 0)
            )
            value = ttk.Label(
                result_panel, text="—", font=("Segoe UI", 11, "bold"),
                wraplength=190, anchor="e", justify="right",
            )
            value.grid(row=row, column=1, sticky="ew", padx=(10, 0), pady=(0, 6))
            self.detail_labels[key] = value

        ttk.Separator(result_panel).grid(row=10, column=0, sticky="ew", pady=12)
        ttk.Label(result_panel, text="Keterangan", style="Muted.TLabel").grid(
            row=11, column=0, sticky="w"
        )
        self.message_label = ttk.Label(
            result_panel, text="Jalankan pemeriksaan untuk melihat detail.",
            wraplength=330, justify="left", font=("Segoe UI", 10),
        )
        self.message_label.grid(row=12, column=0, sticky="nw", pady=(4, 0))

        ttk.Separator(result_panel).grid(row=13, column=0, columnspan=2, sticky="ew", pady=12)
        ttk.Label(result_panel, text="Harga Buah", style="Section.TLabel").grid(
            row=14, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )
        ttk.Label(result_panel, text="Masukkan harga buah (Rp)", style="Muted.TLabel").grid(
            row=15, column=0, columnspan=2, sticky="w", pady=(0, 4)
        )
        self.price_var = tk.StringVar()
        self.price_entry = ttk.Entry(result_panel, textvariable=self.price_var)
        self.price_entry.grid(row=16, column=0, columnspan=2, sticky="ew")
        self.price_var.trace_add("write", self._on_price_changed)
        ttk.Label(result_panel, text="Harga setelah penilaian", style="Muted.TLabel").grid(
            row=17, column=0, columnspan=2, sticky="w", pady=(10, 2)
        )
        self.calculated_price_label = ttk.Label(
            result_panel, text="Jalankan pemeriksaan untuk melihat hasil harga.",
            font=("Segoe UI", 11, "bold"), wraplength=330,
        )
        self.calculated_price_label.grid(row=18, column=0, columnspan=2, sticky="w")

        self.status_var = tk.StringVar(value="Siap")
        status = tk.Label(
            outer, textvariable=self.status_var, anchor="w",
            bg=COLORS["background"], fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        status.pack(fill="x", pady=(10, 0))

    def choose_image(self):
        filetypes = [("Gambar", " ".join(f"*{suffix}" for suffix in sorted(SUPPORTED_FORMATS)))]
        path = filedialog.askopenfilename(title="Pilih foto buah", filetypes=filetypes)
        if path:
            self.set_image(Path(path))

    def set_image(self, path: Path):
        try:
            image = Image.open(path).convert("RGB")
            image.verify()
            image = Image.open(path).convert("RGB")
        except (OSError, ValueError) as error:
            messagebox.showerror("Gambar tidak valid", f"Gambar tidak dapat dibuka.\n{error}")
            return
        self.image_path = path
        self.source_image = image
        self.detections = []
        self.results = []
        self.selected_index = 0
        self.price_var.set("")
        self.image_caption.configure(text=path.name)
        self.count_label.configure(text="Tekan Hitung / Periksa untuk menjalankan model.")
        self.position_label.configure(text="— / —")
        self._clear_details()
        self._render_image()
        self.status_var.set("Gambar siap diperiksa")

    def calculate(self):
        if not self.image_path:
            messagebox.showinfo("Pilih gambar", "Pilih gambar atau ambil foto kamera terlebih dahulu.")
            return
        self.calculate_button.configure(state="disabled")
        self.status_var.set("Model sedang memeriksa gambar…")
        self.root.update_idletasks()
        path = self.image_path

        def work():
            try:
                result = inspect_image(str(path))
                self.root.after(0, lambda: self._show_results(result))
            except Exception as error:  # show model/setup errors in the app
                self.root.after(0, lambda error=error: self._show_error(error))

        threading.Thread(target=work, daemon=True).start()

    def _show_results(self, result: dict):
        self.calculate_button.configure(state="normal")
        self.detections = result.get("detections", [])
        self.results = []
        for detection in self.detections:
            fruit = detection.get("fruit", "unknown")
            condition = detection.get("condition", "unknown")
            decision = make_decision(fruit, condition)
            self.results.append(generate_recommendation(
                fruit=fruit,
                condition=condition,
                decision=decision,
                fruit_confidence=detection.get("fruit_confidence", 0),
                condition_confidence=detection.get("condition_confidence"),
            ))
        self.selected_index = 0
        count = len(self.results)
        self.count_label.configure(text=f"{count} buah terdeteksi" if count else "Tidak ada buah terdeteksi")
        self.status_var.set("Pemeriksaan selesai" if count else "Model tidak menemukan buah")
        self._show_selected_result()

    def _show_error(self, error: Exception):
        self.calculate_button.configure(state="normal")
        self.status_var.set("Pemeriksaan gagal")
        messagebox.showerror("Gagal memeriksa gambar", str(error))

    def _clear_details(self):
        for label in self.detail_labels.values():
            label.configure(text="—", foreground=COLORS["text"])
        self.message_label.configure(text="Jalankan pemeriksaan untuk melihat detail.")

    def _show_selected_result(self):
        if not self.results:
            self._clear_details()
            self.position_label.configure(text="— / —")
            self.previous_button.configure(state="disabled")
            self.next_button.configure(state="disabled")
            self._render_image()
            return
        result = self.results[self.selected_index]
        detection = self.detections[self.selected_index]
        condition = detection.get("condition", "unknown")
        condition_confidence = result["condition_confidence"]
        discount = result["diskon"]
        values = {
            "fruit": result["fruit"],
            "condition": result["condition"],
            "fruit_confidence": self._percent(result["fruit_confidence"]),
            "condition_confidence": self._percent(condition_confidence),
            "decision": result["decision"],
            "diskon": "Tidak tersedia" if discount is None else str(discount),
            "discount_action": result["discount_action"],
        }
        for key, value in values.items():
            self.detail_labels[key].configure(
                text=value,
                foreground=CONDITION_COLORS.get(condition, COLORS["text"])
                if key == "condition" else COLORS["text"],
            )
        self.message_label.configure(text=result["message"])
        self._update_calculated_price()
        self.position_label.configure(text=f"{self.selected_index + 1} / {len(self.results)}")
        self.previous_button.configure(state="normal")
        self.next_button.configure(state="normal")
        self._render_image()

    @staticmethod
    def _percent(value):
        return "Tidak tersedia" if value is None else f"{value:.2%}"

    def previous_result(self):
        if self.results:
            self.selected_index = (self.selected_index - 1) % len(self.results)
            self._show_selected_result()

    def next_result(self):
        if self.results:
            self.selected_index = (self.selected_index + 1) % len(self.results)
            self._show_selected_result()

    def _on_price_changed(self, *_):
        self._update_calculated_price()

    def _update_calculated_price(self):
        if not hasattr(self, "calculated_price_label"):
            return
        if not self.results:
            self.calculated_price_label.configure(
                text="Jalankan pemeriksaan untuk melihat hasil harga."
            )
            return

        discount = self.results[self.selected_index]["diskon"]
        if discount == "Dibuang":
            self.calculated_price_label.configure(text="Dibuang")
            return

        digits = "".join(character for character in self.price_var.get() if character.isdigit())
        if not digits:
            self.calculated_price_label.configure(text="Masukkan harga buah untuk menghitung.")
            return

        price = int(digits)
        if discount == "50%":
            price = (price + 1) // 2
        formatted_price = f"Rp {price:,}".replace(",", ".")
        self.calculated_price_label.configure(text=formatted_price)

    def _render_image(self):
        if self.source_image is None:
            return
        image = self.source_image.copy()
        if self.detections:
            draw = ImageDraw.Draw(image)
            font_size = max(14, min(28, image.width // 55))
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except OSError:
                font = ImageFont.load_default()
            for index, detection in enumerate(self.detections):
                box = detection.get("box")
                if box is None:
                    continue
                x1, y1, x2, y2 = [int(value) for value in box]
                selected = index == self.selected_index and bool(self.results)
                color = "#1677ff" if selected else CONDITION_COLORS.get(
                    detection.get("condition", "unknown"), CONDITION_COLORS["unknown"]
                )
                width = max(3, image.width // 400) if selected else max(2, image.width // 600)
                draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
                label = (
                    f"{index + 1}. {FRUIT_NAMES.get(detection.get('fruit'), 'Tidak diketahui')} | "
                    f"{CONDITION_NAMES.get(detection.get('condition'), 'Tidak diketahui')}"
                )
                text_box = draw.textbbox((0, 0), label, font=font)
                text_height = text_box[3] - text_box[1]
                text_width = text_box[2] - text_box[0]
                top = max(0, y1 - text_height - 9)
                draw.rectangle((x1, top, x1 + text_width + 12, top + text_height + 8), fill=color)
                draw.text((x1 + 6, top + 3), label, fill="white", font=font)

        width = max(self.image_view.winfo_width(), 320)
        height = max(self.image_view.winfo_height(), 240)
        image.thumbnail((width - 12, height - 12), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(image)
        self.image_view.configure(image=self.preview_photo, text="")

    def _on_resize(self, event):
        if event.widget is self.root and self.source_image is not None:
            self._render_image()

    def open_camera(self):
        try:
            import cv2
        except ImportError:
            messagebox.showerror(
                "Kamera tidak tersedia",
                "Untuk memakai kamera, instal dependensi proyek dengan:\n"
                "pip install -r requirements.txt",
            )
            return
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            camera.release()
            messagebox.showerror("Kamera tidak tersedia", "Kamera tidak dapat dibuka.")
            return
        self.camera = camera
        window = tk.Toplevel(self.root)
        self.camera_window = window
        window.title("Ambil Foto Buah")
        window.configure(bg=COLORS["background"])
        window.transient(self.root)
        window.grab_set()
        self.camera_label = tk.Label(window, bg="#15191d")
        self.camera_label.pack(fill="both", expand=True, padx=12, pady=12)
        buttons = ttk.Frame(window, padding=(12, 0, 12, 12))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Ambil Foto", style="Accent.TButton", command=self.capture_photo).pack(side="right")
        ttk.Button(buttons, text="Tutup", command=self.close_camera).pack(side="right", padx=8)
        window.protocol("WM_DELETE_WINDOW", self.close_camera)
        self._update_camera_frame()

    def _update_camera_frame(self):
        if self.camera is None or self.camera_window is None or not self.camera_window.winfo_exists():
            return
        ok, frame = self.camera.read()
        if ok:
            import cv2
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            image.thumbnail((900, 650), Image.Resampling.LANCZOS)
            self.camera_preview = ImageTk.PhotoImage(image)
            self.camera_label.configure(image=self.camera_preview)
        self.camera_after_id = self.root.after(30, self._update_camera_frame)

    def capture_photo(self):
        if self.camera is None:
            return
        ok, frame = self.camera.read()
        if not ok:
            messagebox.showerror("Kamera gagal", "Tidak dapat mengambil gambar dari kamera.")
            return
        import cv2
        capture_dir = Path(__file__).resolve().parent / "results" / "camera"
        capture_dir.mkdir(parents=True, exist_ok=True)
        path = capture_dir / "capture.png"
        if not cv2.imwrite(str(path), frame):
            messagebox.showerror("Gagal menyimpan", "Foto dari kamera tidak dapat disimpan.")
            return
        self.close_camera()
        self.set_image(path)

    def close_camera(self):
        if self.camera_after_id is not None:
            self.root.after_cancel(self.camera_after_id)
            self.camera_after_id = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        if self.camera_window is not None:
            try:
                self.camera_window.grab_release()
                self.camera_window.destroy()
            except tk.TclError:
                pass
            self.camera_window = None


def main():
    root = tk.Tk()
    FruitInspectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
