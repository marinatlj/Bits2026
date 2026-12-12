"""Tk viewer with no export, browser, or image files."""

from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from .dicom import DecodeError, read_pixels
from .evaluation import evaluate
from .segmentation import MUSCLES, REVIEW_STATES, MuscleMap, lateral_conflicts


class Viewer:
    def __init__(self, root, stacks, rejected, weights, config, reference=None, target=None):
        self.root, self.stacks, self.target = root, stacks, target
        self.weights, self.config, self.reference = weights, config, reference
        self.model = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.series_index, self.index = -1, -1
        self.pixels, self.preview, self.masks = None, None, None
        self.busy = False
        mode = "Evaluación reservada" if reference else "Desarrollo"
        root.title(f"Muscle Decode | {mode}")
        root.geometry("1160x740")
        root.minsize(890, 650)

        controls = ttk.Frame(root, padding=12)
        controls.pack(fill="x")
        self.series = ttk.Combobox(
            controls, width=24, state="readonly",
            values=[f"Serie {i + 1}  ({len(stack.slices)} cortes)" for i, stack in enumerate(stacks)],
        )
        self.series.pack(side="left")
        self.series.bind("<<ComboboxSelected>>", self.select_series)
        self.coverage = ttk.Label(controls)
        self.coverage.pack(side="left", padx=12)
        if rejected:
            ttk.Label(controls, text=f"Series incompatibles: {rejected}").pack(side="right")

        content = ttk.Frame(root, padding=(12, 0, 12, 8))
        content.pack(fill="both", expand=True)
        pane = ttk.Frame(content)
        pane.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(pane, background="#111827", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.slider = tk.Scale(pane, from_=1, to=1, orient="horizontal", resolution=1,
                               showvalue=False, command=self.select_slice)
        self.slider.pack(fill="x")
        self.position = ttk.Label(pane)
        self.position.pack(anchor="w")
        root.bind("<Left>", lambda event: self.move(-1))
        root.bind("<Right>", lambda event: self.move(1))

        sidebar = ttk.Frame(content, padding=(14, 0, 0, 0))
        sidebar.pack(side="right", fill="y")
        self.confirmed = tk.BooleanVar()
        self.confirm = ttk.Checkbutton(
            sidebar, text="Cobertura revisada y corte de medio muslo",
            variable=self.confirmed, command=self.update_controls,
        )
        self.confirm.pack(anchor="w")
        self.run_button = ttk.Button(sidebar, text="Proponer contornos en GPU", command=self.start)
        self.run_button.pack(fill="x", pady=(6, 8))
        self.overlay = tk.BooleanVar(value=True)
        ttk.Checkbutton(sidebar, text="Mostrar contornos", variable=self.overlay,
                        command=self.draw).pack(anchor="w")

        self.visible, self.options, self.findings = {}, {}, {}
        for code, (name, side, color) in MUSCLES.items():
            row = ttk.Frame(sidebar, padding=(0, 6, 0, 0))
            row.pack(fill="x")
            tk.Label(row, background=color, width=2).pack(side="left")
            self.visible[code] = tk.BooleanVar(value=True)
            ttk.Checkbutton(row, text=f"{name} {side}", variable=self.visible[code],
                            command=self.draw).pack(side="left")
            self.findings[code] = ttk.Label(row)
            self.findings[code].pack(side="right")
            option = ttk.Combobox(sidebar, values=REVIEW_STATES, state="disabled", width=33)
            option.current(0)
            option.pack(fill="x")
            self.options[code] = option

        self.status = ttk.Label(sidebar, wraplength=320, justify="left")
        self.status.pack(fill="x", pady=8)
        if reference is not None:
            self.score_button = ttk.Button(sidebar, text="Comparar con referencia experta",
                                           command=self.show_scores)
            self.score_button.pack(fill="x")
        self.series.current(target[0] if target else 0)
        self.select_series()

    @property
    def stack(self):
        return self.stacks[self.series_index]

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def select_series(self, _event=None):
        self.series_index = self.series.current()
        initial = self.target[1] if self.target and self.target[0] == self.series_index else self.stack.midpoint
        positions = self.stack.positions
        span = positions[-1] - positions[0]
        coverage = f"{span:.1f} mm entre extremos"
        if len(positions) > 1:
            coverage += f"  |  Paso mediano {self.stack.step:.1f} mm  |  Máximo {np.diff(positions).max():.1f} mm"
        self.coverage.configure(text=coverage)
        self.slider.configure(to=len(positions))
        self.slider.set(initial + 1)
        self.index = -1
        self.select_slice(initial + 1)

    def select_slice(self, value):
        index = int(float(value)) - 1
        if self.busy or self.index == index:
            return
        self.index = index
        self.pixels, self.preview, self.masks = None, None, None
        self.confirmed.set(False)
        for code in MUSCLES:
            self.options[code].current(0)
            self.findings[code].configure(text="")
        distance = self.stack.positions[index] - self.stack.positions[0]
        self.position.configure(text=f"Corte {index + 1}/{len(self.stack.slices)}  |  "
                                     f"{distance:.1f} mm desde el extremo inferior")
        try:
            self.pixels, self.preview = read_pixels(self.stack.slices[index])
            if self.target and self.target != (self.series_index, self.index):
                self.status.configure(text="Navegación de cobertura. La evaluación usa el corte experto fijado.")
            else:
                self.status.configure(text="Recorred la serie y confirmad la cobertura antes de segmentar.")
        except DecodeError as error:
            self.status.configure(text=str(error))
        self.update_controls()
        self.draw()

    def move(self, offset):
        if not self.busy and self.root.focus_get() not in (self.series, *self.options.values()):
            index = min(max(self.index + offset, 0), len(self.stack.slices) - 1)
            self.slider.set(index + 1)

    def update_controls(self):
        can_select = self.pixels is not None and not self.busy
        can_infer = can_select and (self.target is None or self.target == (self.series_index, self.index))
        self.confirm.configure(state="normal" if can_infer else "disabled")
        self.run_button.configure(
            state="normal" if can_infer and self.confirmed.get() and self.masks is None else "disabled",
        )
        for option in self.options.values():
            option.configure(state="readonly" if self.masks is not None else "disabled")
        if self.reference is not None:
            self.score_button.configure(state="normal" if self.masks is not None else "disabled")

    def draw(self, _event=None):
        self.canvas.delete("all")
        if self.preview is None:
            return
        slc = self.stack.slices[self.index]
        height_mm, width_mm = np.asarray(slc.shape) * slc.spacing
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = max(0.01, min((width - 100) / width_mm, (height - 50) / height_mm))
        size = max(1, round(width_mm * scale)), max(1, round(height_mm * scale))
        image = Image.fromarray(self.preview).resize(size, Image.Resampling.BILINEAR).convert("RGB")
        if self.masks is not None and self.overlay.get():
            rgb = np.array(image)
            for code, mask in self.masks.items():
                if self.visible[code].get() and mask.any():
                    grid = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST), dtype=bool)
                    pad = np.pad(grid, 1)
                    interior = pad[1:-1, :-2] & pad[1:-1, 2:] & pad[:-2, 1:-1] & pad[2:, 1:-1]
                    color = MUSCLES[code][2]
                    rgb[grid & ~interior] = tuple(bytes.fromhex(color[1:]))
            image = Image.fromarray(rgb)
        self.photo = ImageTk.PhotoImage(image)
        center_x, center_y = width / 2, height / 2
        self.canvas.create_image(center_x, center_y, image=self.photo)
        left, right, top, bottom = slc.edge_labels()
        for x, y, label in (
            (center_x - size[0] / 2 - 25, center_y, left),
            (center_x + size[0] / 2 + 25, center_y, right),
            (center_x, center_y - size[1] / 2 - 12, top),
            (center_x, center_y + size[1] / 2 + 12, bottom),
        ):
            self.canvas.create_text(x, y, text=label, fill="white")

    def start(self):
        self.busy = True
        self.series.configure(state="disabled")
        self.slider.configure(state="disabled")
        self.status.configure(text="MuscleMap está procesando el corte en GPU…")
        self.update_controls()
        slc = self.stack.slices[self.index]
        future = self.pool.submit(self.predict, self.pixels, slc.affine_ras(self.stack.step))
        self.root.after(100, self.finish, future)

    def predict(self, pixels, affine):
        if self.model is None:
            self.model = MuscleMap(self.weights, self.config)
        return self.model.predict(pixels, affine)

    def finish(self, future):
        if not future.done():
            self.root.after(100, self.finish, future)
            return
        try:
            self.masks = future.result()
            conflicts = lateral_conflicts(self.stack.slices[self.index], self.masks)
            for code, mask in self.masks.items():
                text = "Revisar lado" if code in conflicts else ("Propuesto" if mask.any() else "Sin propuesta")
                self.findings[code].configure(text=text)
            self.status.configure(text="GPU completada. Revisad los seis bordes y su lateralidad.")
        except DecodeError as error:
            self.status.configure(text=str(error))
        except Exception:
            self.status.configure(text="Falló la inferencia. Comprobad CUDA, MONAI y la memoria disponible.")
        finally:
            self.busy = False
            self.series.configure(state="readonly")
            self.slider.configure(state="normal")
            self.update_controls()
        self.draw()

    def show_scores(self):
        review = {code: option.get() for code, option in self.options.items()}
        try:
            scores = evaluate(self.masks, self.reference, review)
        except DecodeError as error:
            messagebox.showinfo("Revisión pendiente", str(error), parent=self.root)
            return
        lines = []
        for code, score in scores.items():
            name, side, _ = MUSCLES[code]
            dice = "—" if score.dice is None else f"{score.dice:.3f}"
            flags = [label for flag, label in (
                (score.omission, "omisión"), (score.reference_not_evaluable, "referencia no evaluable"),
                (score.review_not_evaluable, "revisión no evaluable"),
            ) if flag]
            detail = f" ({', '.join(flags)})" if flags else ""
            lines.append(f"{name} {side}   Dice {dice}{detail}")
        lines.extend((
            "",
            f"Omisiones: {sum(score.omission for score in scores.values())}/6",
            f"No evaluables en la referencia: {sum(score.reference_not_evaluable for score in scores.values())}/6",
            f"No evaluables en la revisión: {sum(score.review_not_evaluable for score in scores.values())}/6",
        ))
        window = tk.Toplevel(self.root)
        window.title("Evaluación del corte reservado")
        ttk.Label(window, text="\n".join(lines), justify="left", padding=18).pack()
        ttk.Button(window, text="Cerrar", command=window.destroy).pack(pady=(0, 12))
