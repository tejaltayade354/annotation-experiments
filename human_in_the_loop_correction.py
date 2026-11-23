"""
Human-in-the-Loop (HITL) Bounding Box Correction Tool
=====================================================
Experiment 2: AI-Assisted Interactive Annotation Correction
Uses pretrained RT-DETR model predictions as initial suggestions,
allowing human annotators to:
  - Select, Move, and Resize bounding boxes (using corner handles).
  - Delete false positive / redundant boxes.
  - Draw new bounding boxes for missed objects.
  - Correct or update class labels.
  - Save original AI predictions and human-corrected annotations separately.
"""

import sys
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk, ImageDraw, ImageFont
from ultralytics import RTDETR

# Color palette for canvas boxes and tags
BOX_COLORS = {
    "default": "#00E5FF",      # Cyan for AI boxes
    "selected": "#FF3D00",     # Vivid Red/Orange for selected box
    "modified": "#FFD600",     # Yellow for user-modified boxes
    "added": "#76FF03",        # Neon green for user-drawn boxes
    "handle": "#FFFFFF",       # White for resize handles
}

HANDLE_SIZE = 8


class BoundingBox:
    """Represents a single bounding box annotation with interaction state."""

    def __init__(self, box_id, class_name, confidence, x1, y1, x2, y2, status="ai_predicted"):
        self.box_id = box_id
        self.class_name = class_name
        self.confidence = confidence
        self.x1 = min(x1, x2)
        self.y1 = min(y1, y2)
        self.x2 = max(x1, x2)
        self.y2 = max(y1, y2)
        self.status = status  # 'ai_predicted', 'modified', or 'added'

    def update_coords(self, x1, y1, x2, y2):
        self.x1 = min(x1, x2)
        self.y1 = min(y1, y2)
        self.x2 = max(x1, x2)
        self.y2 = max(y1, y2)
        if self.status == "ai_predicted":
            self.status = "modified"

    def set_class_name(self, new_name):
        if self.class_name != new_name:
            self.class_name = new_name
            if self.status == "ai_predicted":
                self.status = "modified"

    def contains(self, px, py):
        return self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2


class HITLCorrectionApp:
    """Tkinter Desktop UI for Human-in-the-Loop Bounding Box Correction."""

    def __init__(self, root, image_path="images/test_image.jpg", model_name="rtdetr-l.pt", output_dir="outputs"):
        self.root = root
        self.root.title("Human-in-the-Loop Bounding Box Correction | RT-DETR")
        self.root.geometry("1300x820")
        self.root.minsize(1050, 680)

        self.image_path = Path(image_path)
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Validate input image
        if not self.image_path.exists():
            messagebox.showerror("Error", f"Input image not found: {self.image_path.resolve()}")
            sys.exit(1)

        # Load image & compute canvas scale
        self.orig_image = Image.open(self.image_path).convert("RGB")
        self.orig_w, self.orig_h = self.orig_image.size

        # Fit display size to screen nicely (max 880x660)
        max_canvas_w, max_canvas_h = 880, 660
        scale_w = max_canvas_w / self.orig_w
        scale_h = max_canvas_h / self.orig_h
        self.scale = min(scale_w, scale_h, 1.0)
        self.disp_w = int(self.orig_w * self.scale)
        self.disp_h = int(self.orig_h * self.scale)

        self.display_image = self.orig_image.resize((self.disp_w, self.disp_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(self.display_image)

        # State variables
        self.boxes = []
        self.original_predictions = []
        self.selected_box = None
        self.current_mode = "SELECT"  # 'SELECT' or 'DRAW'
        self.drag_mode = None          # 'MOVE', 'RESIZE_NW', 'RESIZE_NE', etc.
        self.drag_start = (0, 0)
        self.orig_box_coords = None
        self.active_handle = None
        self.draw_start = None
        self.temp_draw_id = None
        self.next_id = 1

        # Run RT-DETR inference and cache original predictions
        self._generate_ai_predictions()

        # Build UI layout
        self._build_ui()
        self._bind_events()
        self._refresh_canvas()
        self._refresh_table()

    # ------------------------------------------------------------------
    # Step 1: AI Prediction & Baseline Caching
    # ------------------------------------------------------------------
    def _generate_ai_predictions(self):
        """Run RT-DETR prediction and save original AI predictions separately."""
        print(f"[*] Running RT-DETR ({self.model_name}) on {self.image_path}...")
        try:
            model = RTDETR(self.model_name)
            results = model.predict(source=str(self.image_path), conf=0.35, verbose=False)
            result = results[0]
            boxes = result.boxes
            names = result.names
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to run RT-DETR model:\n{e}")
            sys.exit(1)

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            xyxy = [float(c) for c in boxes.xyxy[i].tolist()]
            cls_name = names.get(cls_id, f"class_{cls_id}")

            box_obj = BoundingBox(
                box_id=self.next_id,
                class_name=cls_name,
                confidence=round(conf, 4),
                x1=xyxy[0],
                y1=xyxy[1],
                x2=xyxy[2],
                y2=xyxy[3],
                status="ai_predicted",
            )
            self.boxes.append(box_obj)
            self.original_predictions.append({
                "id": self.next_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "bbox_xyxy": [round(c, 2) for c in xyxy],
            })
            self.next_id += 1

        # Requirement 6: Save original AI predictions separately
        orig_file = self.output_dir / "original_ai_predictions.json"
        with open(orig_file, "w", encoding="utf-8") as f:
            json.dump({
                "source_image": str(self.image_path.name),
                "model": self.model_name,
                "total_predictions": len(self.original_predictions),
                "predictions": self.original_predictions,
            }, f, indent=4)
        print(f"[+] Saved baseline AI predictions to: {orig_file}")

    # ------------------------------------------------------------------
    # Step 2: Build GUI Layout
    # ------------------------------------------------------------------
    def _build_ui(self):
        # Top toolbar
        toolbar = ttk.Frame(self.root, padding="6 6 6 6")
        toolbar.pack(side=tk.TOP, fill=tk.X)

        title_lbl = ttk.Label(
            toolbar,
            text="Human-in-the-Loop Bounding Box Correction",
            font=("Segoe UI", 12, "bold"),
        )
        title_lbl.pack(side=tk.LEFT, padx=10)

        self.mode_var = tk.StringVar(value="SELECT")
        btn_select = ttk.Radiobutton(
            toolbar, text="Select / Move / Resize (S)", value="SELECT",
            variable=self.mode_var, command=self._on_mode_change
        )
        btn_select.pack(side=tk.LEFT, padx=5)

        btn_draw = ttk.Radiobutton(
            toolbar, text="Draw New Box (D)", value="DRAW",
            variable=self.mode_var, command=self._on_mode_change
        )
        btn_draw.pack(side=tk.LEFT, padx=5)

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        btn_save = tk.Button(
            toolbar, text="💾 Save Corrections (Ctrl+S)", bg="#2E7D32", fg="white",
            font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=2,
            command=self.save_corrections,
        )
        btn_save.pack(side=tk.RIGHT, padx=5)

        btn_reset = ttk.Button(toolbar, text="↺ Reset to AI Baseline", command=self._reset_to_baseline)
        btn_reset.pack(side=tk.RIGHT, padx=5)

        # Main horizontal split
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Left: Canvas area
        canvas_frame = ttk.Frame(main_pane)
        main_pane.add(canvas_frame, weight=3)

        self.canvas = tk.Canvas(
            canvas_frame,
            width=self.disp_w,
            height=self.disp_h,
            bg="#1E1E1E",
            highlightthickness=1,
            highlightbackground="#444444",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas_img_id = self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)

        # Right: Side control panel
        side_panel = ttk.Frame(main_pane, padding="10 10 10 10")
        main_pane.add(side_panel, weight=1)

        # Box editing section
        edit_group = ttk.LabelFrame(side_panel, text="Edit Selected Bounding Box", padding="8 8 8 8")
        edit_group.pack(fill=tk.X, pady=(0, 10))

        lbl_info = ttk.Label(edit_group, text="Selected Box ID:")
        lbl_info.grid(row=0, column=0, sticky=tk.W, pady=2)
        self.lbl_selected_id = ttk.Label(edit_group, text="None", font=("Segoe UI", 9, "bold"))
        self.lbl_selected_id.grid(row=0, column=1, sticky=tk.W, pady=2)

        ttk.Label(edit_group, text="Class Label:").grid(row=1, column=0, sticky=tk.W, pady=4)
        self.entry_label = ttk.Entry(edit_group, width=18)
        self.entry_label.grid(row=1, column=1, sticky=tk.EW, pady=4)

        btn_update_label = ttk.Button(edit_group, text="Apply Label", command=self._update_selected_label)
        btn_update_label.grid(row=2, column=1, sticky=tk.E, pady=2)

        self.btn_delete = tk.Button(
            edit_group, text="🗑 Delete Box (Del)", bg="#C62828", fg="white",
            relief=tk.FLAT, padx=6, pady=2, command=self._delete_selected_box
        )
        self.btn_delete.grid(row=3, column=0, columnspan=2, sticky=tk.EW, pady=6)

        # Table section
        list_group = ttk.LabelFrame(side_panel, text="All Annotations", padding="6 6 6 6")
        list_group.pack(fill=tk.BOTH, expand=True)

        cols = ("id", "class", "conf", "status")
        self.tree = ttk.Treeview(list_group, columns=cols, show="headings", height=14)
        self.tree.heading("id", text="#")
        self.tree.heading("class", text="Class")
        self.tree.heading("conf", text="Confidence")
        self.tree.heading("status", text="Status")

        self.tree.column("id", width=35, anchor=tk.CENTER)
        self.tree.column("class", width=95, anchor=tk.W)
        self.tree.column("conf", width=75, anchor=tk.CENTER)
        self.tree.column("status", width=90, anchor=tk.CENTER)

        tree_scroll = ttk.Scrollbar(list_group, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # Instructions / Help
        help_group = ttk.LabelFrame(side_panel, text="Quick Guide", padding="6 6 6 6")
        help_group.pack(fill=tk.X, pady=(10, 0))
        help_text = (
            "• Click box to Select\n"
            "• Drag center to Move\n"
            "• Drag corner handles to Resize\n"
            "• Press Delete to remove selected box\n"
            "• Switch to 'Draw' to add missing boxes\n"
            "• Click Save when corrections are done"
        )
        ttk.Label(help_group, text=help_text, justify=tk.LEFT, font=("Segoe UI", 8)).pack(anchor=tk.W)

        # Bottom status bar
        self.status_var = tk.StringVar(value="Ready. Click any box to select and edit.")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding="4 2 4 2")
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ------------------------------------------------------------------
    # Step 3: Event Bindings
    # ------------------------------------------------------------------
    def _bind_events(self):
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<Motion>", self._on_canvas_hover)

        self.root.bind("<Delete>", lambda e: self._delete_selected_box())
        self.root.bind("<BackSpace>", lambda e: self._delete_selected_box())
        self.root.bind("<Control-s>", lambda e: self.save_corrections())
        self.root.bind("s", lambda e: self._set_mode("SELECT"))
        self.root.bind("d", lambda e: self._set_mode("DRAW"))
        self.root.bind("<Escape>", lambda e: self._deselect_all())

    # ------------------------------------------------------------------
    # Step 4: Canvas Coordinate Transformations & Rendering
    # ------------------------------------------------------------------
    def _to_canvas(self, x, y):
        return x * self.scale, y * self.scale

    def _to_orig(self, cx, cy):
        return cx / self.scale, cy / self.scale

    def _refresh_canvas(self):
        """Redraw all bounding boxes, labels, and handles on canvas."""
        self.canvas.delete("annotation_item")

        for b in self.boxes:
            cx1, cy1 = self._to_canvas(b.x1, b.y1)
            cx2, cy2 = self._to_canvas(b.x2, b.y2)

            is_sel = (b == self.selected_box)
            if is_sel:
                box_color = BOX_COLORS["selected"]
                line_width = 3
            elif b.status == "added":
                box_color = BOX_COLORS["added"]
                line_width = 2
            elif b.status == "modified":
                box_color = BOX_COLORS["modified"]
                line_width = 2
            else:
                box_color = BOX_COLORS["default"]
                line_width = 2

            # Rectangle
            self.canvas.create_rectangle(
                cx1, cy1, cx2, cy2,
                outline=box_color, width=line_width,
                tags=("annotation_item", f"box_{b.box_id}")
            )

            # Label tag
            tag_text = f"#{b.box_id} {b.class_name}"
            if b.confidence:
                tag_text += f" ({int(b.confidence * 100)}%)"

            # Tag background
            self.canvas.create_rectangle(
                cx1, max(0, cy1 - 18), cx1 + len(tag_text) * 7.5 + 8, cy1,
                fill=box_color, outline=box_color,
                tags=("annotation_item", f"tag_{b.box_id}")
            )
            # Tag text
            self.canvas.create_text(
                cx1 + 4, max(9, cy1 - 9), text=tag_text, anchor=tk.W,
                fill="#000000", font=("Segoe UI", 8, "bold"),
                tags=("annotation_item", f"tag_txt_{b.box_id}")
            )

            # If selected, draw 4 corner resize handles
            if is_sel:
                corners = {
                    "NW": (cx1, cy1),
                    "NE": (cx2, cy1),
                    "SW": (cx1, cy2),
                    "SE": (cx2, cy2),
                }
                for code, (hx, hy) in corners.items():
                    hs = HANDLE_SIZE / 2
                    self.canvas.create_rectangle(
                        hx - hs, hy - hs, hx + hs, hy + hs,
                        fill=BOX_COLORS["handle"], outline="#000000",
                        tags=("annotation_item", "handle", f"handle_{code}")
                    )

    def _refresh_table(self):
        """Synchronize Treeview with current list of annotations."""
        for item in self.tree.get_children():
            self.tree.delete(item)

        for b in self.boxes:
            conf_str = f"{b.confidence * 100:.1f}%" if b.confidence else "N/A"
            status_map = {
                "ai_predicted": "AI",
                "modified": "Modified",
                "added": "Added",
            }
            item_id = self.tree.insert(
                "", tk.END,
                values=(b.box_id, b.class_name, conf_str, status_map.get(b.status, b.status))
            )
            if b == self.selected_box:
                self.tree.selection_set(item_id)
                self.tree.see(item_id)

    # ------------------------------------------------------------------
    # Step 5: Mouse Interaction (Select, Move, Resize, Draw)
    # ------------------------------------------------------------------
    def _find_handle_at(self, cx, cy):
        """Check if mouse is over a resize handle of the selected box."""
        if not self.selected_box:
            return None

        cx1, cy1 = self._to_canvas(self.selected_box.x1, self.selected_box.y1)
        cx2, cy2 = self._to_canvas(self.selected_box.x2, self.selected_box.y2)
        hs = HANDLE_SIZE + 4

        corners = {
            "NW": (cx1, cy1),
            "NE": (cx2, cy1),
            "SW": (cx1, cy2),
            "SE": (cx2, cy2),
        }
        for code, (hx, hy) in corners.items():
            if abs(cx - hx) <= hs and abs(cy - hy) <= hs:
                return code
        return None

    def _find_box_at(self, cx, cy):
        """Find the innermost bounding box containing canvas coordinate."""
        ox, oy = self._to_orig(cx, cy)
        # Search backwards so recently added or top boxes are picked first
        for b in reversed(self.boxes):
            if b.contains(ox, oy):
                return b
        return None

    def _on_canvas_press(self, event):
        cx, cy = event.x, event.y

        # Mode: DRAW NEW BOX
        if self.current_mode == "DRAW":
            self.draw_start = (cx, cy)
            self.temp_draw_id = self.canvas.create_rectangle(
                cx, cy, cx, cy, outline=BOX_COLORS["added"], width=2, dash=(4, 4), tags="temp_box"
            )
            return

        # Mode: SELECT / EDIT
        handle = self._find_handle_at(cx, cy)
        if handle:
            self.drag_mode = f"RESIZE_{handle}"
            self.drag_start = (cx, cy)
            self.orig_box_coords = (
                self.selected_box.x1, self.selected_box.y1,
                self.selected_box.x2, self.selected_box.y2
            )
            return

        clicked_box = self._find_box_at(cx, cy)
        if clicked_box:
            self.selected_box = clicked_box
            self.drag_mode = "MOVE"
            self.drag_start = (cx, cy)
            self.orig_box_coords = (
                self.selected_box.x1, self.selected_box.y1,
                self.selected_box.x2, self.selected_box.y2
            )
            self._update_edit_panel()
            self._refresh_canvas()
            self._refresh_table()
        else:
            self._deselect_all()

    def _on_canvas_drag(self, event):
        cx, cy = event.x, event.y

        # Mode: DRAW NEW BOX
        if self.current_mode == "DRAW" and self.draw_start:
            x0, y0 = self.draw_start
            self.canvas.coords(self.temp_draw_id, x0, y0, cx, cy)
            return

        # Mode: MOVE or RESIZE
        if not self.selected_box or not self.drag_mode:
            return

        dx_orig, dy_orig = (cx - self.drag_start[0]) / self.scale, (cy - self.drag_start[1]) / self.scale
        ox1, oy1, ox2, oy2 = self.orig_box_coords

        if self.drag_mode == "MOVE":
            new_x1 = max(0, min(self.orig_w, ox1 + dx_orig))
            new_y1 = max(0, min(self.orig_h, oy1 + dy_orig))
            w = ox2 - ox1
            h = oy2 - oy1
            new_x2 = min(self.orig_w, new_x1 + w)
            new_y2 = min(self.orig_h, new_y1 + h)
            self.selected_box.update_coords(new_x1, new_y1, new_x2, new_y2)

        elif self.drag_mode == "RESIZE_NW":
            self.selected_box.update_coords(min(ox2 - 5, ox1 + dx_orig), min(oy2 - 5, oy1 + dy_orig), ox2, oy2)
        elif self.drag_mode == "RESIZE_NE":
            self.selected_box.update_coords(ox1, min(oy2 - 5, oy1 + dy_orig), max(ox1 + 5, ox2 + dx_orig), oy2)
        elif self.drag_mode == "RESIZE_SW":
            self.selected_box.update_coords(min(ox2 - 5, ox1 + dx_orig), oy1, ox2, max(oy1 + 5, oy2 + dy_orig))
        elif self.drag_mode == "RESIZE_SE":
            self.selected_box.update_coords(ox1, oy1, max(ox1 + 5, ox2 + dx_orig), max(oy1 + 5, oy2 + dy_orig))

        self._refresh_canvas()

    def _on_canvas_release(self, event):
        cx, cy = event.x, event.y

        # Finalize drawing new box
        if self.current_mode == "DRAW" and self.draw_start:
            self.canvas.delete("temp_box")
            x0, y0 = self.draw_start
            self.draw_start = None

            # Ignore tiny accidental clicks (< 10 px)
            if abs(cx - x0) > 10 and abs(cy - y0) > 10:
                ox1, oy1 = self._to_orig(min(x0, cx), min(y0, cy))
                ox2, oy2 = self._to_orig(max(x0, cx), max(y0, cy))

                # Prompt annotator for class label
                default_lbl = self.entry_label.get().strip() or "object"
                label = simpledialog.askstring(
                    "New Object Label",
                    "Enter class label for new bounding box:",
                    initialvalue=default_lbl,
                    parent=self.root,
                )
                if label:
                    new_box = BoundingBox(
                        box_id=self.next_id,
                        class_name=label.strip().lower(),
                        confidence=None,
                        x1=ox1, y1=oy1, x2=ox2, y2=oy2,
                        status="added"
                    )
                    self.next_id += 1
                    self.boxes.append(new_box)
                    self.selected_box = new_box
                    self.status_var.set(f"Added new #{new_box.box_id} ({new_box.class_name}).")
                else:
                    self.status_var.set("Canceled adding new box.")
            self._set_mode("SELECT")
            self._update_edit_panel()
            self._refresh_canvas()
            self._refresh_table()
            return

        self.drag_mode = None
        self.drag_start = (0, 0)
        self.orig_box_coords = None
        self._refresh_canvas()
        self._refresh_table()

    def _on_canvas_hover(self, event):
        """Update cursor style based on hover (move vs corner resize)."""
        if self.current_mode == "DRAW":
            self.canvas.config(cursor="crosshair")
            return

        handle = self._find_handle_at(event.x, event.y)
        if handle in ("NW", "SE"):
            self.canvas.config(cursor="size_nw_se")
        elif handle in ("NE", "SW"):
            self.canvas.config(cursor="size_ne_sw")
        elif self._find_box_at(event.x, event.y):
            self.canvas.config(cursor="fleur")
        else:
            self.canvas.config(cursor="arrow")

    # ------------------------------------------------------------------
    # Step 6: Mode, Label, and Selection Handlers
    # ------------------------------------------------------------------
    def _on_mode_change(self):
        self._set_mode(self.mode_var.get())

    def _set_mode(self, mode):
        self.current_mode = mode
        self.mode_var.set(mode)
        if mode == "DRAW":
            self.status_var.set("Mode: DRAW NEW BOX. Click and drag on canvas to outline an object.")
        else:
            self.status_var.set("Mode: SELECT / EDIT. Click a box to move/resize handles, or press Del.")

    def _on_tree_select(self, event):
        selected_items = self.tree.selection()
        if not selected_items:
            return
        item_vals = self.tree.item(selected_items[0], "values")
        box_id = int(item_vals[0])
        for b in self.boxes:
            if b.box_id == box_id:
                self.selected_box = b
                break
        self._update_edit_panel()
        self._refresh_canvas()

    def _update_edit_panel(self):
        if self.selected_box:
            self.lbl_selected_id.config(text=f"#{self.selected_box.box_id} ({self.selected_box.status})")
            self.entry_label.delete(0, tk.END)
            self.entry_label.insert(0, self.selected_box.class_name)
            self.status_var.set(f"Selected #{self.selected_box.box_id} [{self.selected_box.class_name}]. Drag to move, handles to resize.")
        else:
            self.lbl_selected_id.config(text="None")
            self.entry_label.delete(0, tk.END)

    def _update_selected_label(self):
        """Requirement 5: Allow users to change incorrect object labels."""
        if not self.selected_box:
            messagebox.showinfo("Notice", "Please select a bounding box first.")
            return

        new_label = self.entry_label.get().strip().lower()
        if not new_label:
            messagebox.showwarning("Warning", "Class label cannot be empty.")
            return

        old_label = self.selected_box.class_name
        self.selected_box.set_class_name(new_label)
        self.status_var.set(f"Updated #{self.selected_box.box_id} label: '{old_label}' -> '{new_label}'")
        self._update_edit_panel()
        self._refresh_canvas()
        self._refresh_table()

    def _delete_selected_box(self):
        """Requirement 4: Allow users to delete bounding boxes."""
        if not self.selected_box:
            return
        deleted_id = self.selected_box.box_id
        self.boxes = [b for b in self.boxes if b != self.selected_box]
        self.selected_box = None
        self.status_var.set(f"Deleted bounding box #{deleted_id}.")
        self._update_edit_panel()
        self._refresh_canvas()
        self._refresh_table()

    def _deselect_all(self):
        self.selected_box = None
        self._update_edit_panel()
        self._refresh_canvas()
        self.status_var.set("Deselected all boxes.")

    def _reset_to_baseline(self):
        """Reset all boxes back to original AI predictions."""
        if messagebox.askyesno("Reset Annotations", "Discard all manual corrections and reload AI baseline?"):
            self.boxes = []
            for pred in self.original_predictions:
                coords = pred["bbox_xyxy"]
                self.boxes.append(BoundingBox(
                    box_id=pred["id"],
                    class_name=pred["class_name"],
                    confidence=pred["confidence"],
                    x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3],
                    status="ai_predicted"
                ))
            self.selected_box = None
            self._update_edit_panel()
            self._refresh_canvas()
            self._refresh_table()
            self.status_var.set("Reset to original AI predictions.")

    # ------------------------------------------------------------------
    # Step 7: Save Corrected Annotations (JSON & Annotated Image)
    # ------------------------------------------------------------------
    def save_corrections(self):
        """Requirement 7: Save manually corrected annotations in outputs/corrected_annotations.json."""
        corrected_data = []
        for b in self.boxes:
            corrected_data.append({
                "id": b.box_id,
                "class_name": b.class_name,
                "confidence": b.confidence,
                "status": b.status,
                "bbox_xyxy": [round(b.x1, 2), round(b.y1, 2), round(b.x2, 2), round(b.y2, 2)],
            })

        output_json = self.output_dir / "corrected_annotations.json"
        summary = {
            "source_image": str(self.image_path.name),
            "model_baseline": self.model_name,
            "total_corrected_annotations": len(corrected_data),
            "annotations": corrected_data,
        }

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4)

        # Save corrected annotated image
        annotated_img = self.orig_image.copy()
        draw = ImageDraw.Draw(annotated_img)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None

        for b in self.boxes:
            box_color = (0, 229, 255) if b.status == "ai_predicted" else (255, 214, 0)
            if b.status == "added":
                box_color = (118, 255, 3)

            # Draw rectangle (width 3)
            draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=box_color, width=3)

            # Draw label
            tag = f"#{b.box_id} {b.class_name}"
            draw.rectangle([b.x1, max(0, b.y1 - 18), b.x1 + len(tag) * 8, b.y1], fill=box_color)
            draw.text((b.x1 + 3, max(0, b.y1 - 16)), tag, fill=(0, 0, 0), font=font)

        out_img_path = self.output_dir / "corrected_annotated_image.jpg"
        annotated_img.save(out_img_path)

        print(f"[+] Saved corrected annotations to: {output_json}")
        print(f"[+] Saved corrected visual image to: {out_img_path}")
        self.status_var.set("Saved! outputs/corrected_annotations.json updated.")
        messagebox.showinfo(
            "Saved Successfully",
            f"Annotations saved to:\n{output_json}\n\nAnnotated image saved to:\n{out_img_path}"
        )


def main():
    image_arg = sys.argv[1] if len(sys.argv) > 1 else "images/test_image.jpg"
    root = tk.Tk()
    app = HITLCorrectionApp(root, image_path=image_arg, model_name="rtdetr-l.pt", output_dir="outputs")
    root.mainloop()


if __name__ == "__main__":
    main()
