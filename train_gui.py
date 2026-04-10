import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import threading
import sys
import os
from pathlib import Path
import subprocess

# Check CUDA availability at startup
def check_cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False

CUDA_AVAILABLE = check_cuda_available()


class TextRedirector:
    """Chuyển hướng stdout/stderr vào Text widget"""
    def __init__(self, text_widget):
        self.text_widget = text_widget

    def write(self, string):
        self.text_widget.configure(state='normal')
        self.text_widget.insert('end', string)
        self.text_widget.see('end')
        self.text_widget.configure(state='disabled')
        self.text_widget.update_idletasks()

    def flush(self):
        pass


class YOLOTrainingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO Training Manager")
        self.root.geometry("900x700")
        self.root.resizable(True, True)

        # Variables
        self.data_yaml_path = tk.StringVar()
        self.onnx_output_dir = tk.StringVar()
        self.task_type = tk.StringVar(value="detect")
        self.model_size = tk.StringVar(value="n")
        self.epochs = tk.IntVar(value=50)
        self.img_size = tk.IntVar(value=640)
        self.use_gpu = tk.BooleanVar(value=CUDA_AVAILABLE)
        self.is_training = False
        self.trained_model = None

        self.create_widgets()

    def create_widgets(self):
        # ============ PHẦN 1: CHỌN DATA.YAML ============
        data_frame = ttk.LabelFrame(self.root, text="Dataset Configuration", padding=10)
        data_frame.pack(fill="x", padx=10, pady=5)

        ttk.Label(data_frame, text="data.yaml Path:").grid(row=0, column=0, sticky="w", padx=5)
        ttk.Entry(data_frame, textvariable=self.data_yaml_path, width=60).grid(row=0, column=1, padx=5)
        ttk.Button(data_frame, text="Browse", command=self.browse_yaml).grid(row=0, column=2, padx=5)

        ttk.Label(data_frame, text="ONNX Output Folder:").grid(row=1, column=0, sticky="w", padx=5, pady=(5,0))
        ttk.Entry(data_frame, textvariable=self.onnx_output_dir, width=60).grid(row=1, column=1, padx=5, pady=(5,0))
        ttk.Button(data_frame, text="Browse", command=self.browse_onnx_dir).grid(row=1, column=2, padx=5, pady=(5,0))

        # ============ PHẦN 2: CẤU HÌNH ============
        config_frame = ttk.LabelFrame(self.root, text="Training Settings", padding=10)
        config_frame.pack(fill="x", padx=10, pady=5)

        # Task Type
        ttk.Label(config_frame, text="Task Type:").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        task_frame = ttk.Frame(config_frame)
        task_frame.grid(row=0, column=1, sticky="w", padx=5, pady=5)
        ttk.Radiobutton(task_frame, text="Detect", variable=self.task_type, value="detect").pack(side="left", padx=5)
        ttk.Radiobutton(task_frame, text="Segment", variable=self.task_type, value="segment").pack(side="left", padx=5)
        ttk.Radiobutton(task_frame, text="OBB (Rotated Box)", variable=self.task_type, value="obb").pack(side="left", padx=5)

        # Model Size
        ttk.Label(config_frame, text="Model Size:").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        model_combo = ttk.Combobox(config_frame, textvariable=self.model_size, values=["n", "s", "m"], state="readonly", width=20)
        model_combo.grid(row=1, column=1, sticky="w", padx=5, pady=5)
        model_combo.current(0)

        # Epochs
        ttk.Label(config_frame, text="Epochs:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(config_frame, textvariable=self.epochs, width=22).grid(row=2, column=1, sticky="w", padx=5, pady=5)

        # Image Size
        ttk.Label(config_frame, text="Image Size:").grid(row=3, column=0, sticky="w", padx=5, pady=5)
        ttk.Entry(config_frame, textvariable=self.img_size, width=22).grid(row=3, column=1, sticky="w", padx=5, pady=5)

        # Device
        gpu_text = "Use GPU (CUDA)" if CUDA_AVAILABLE else "Use GPU (CUDA) - NOT AVAILABLE"
        self.gpu_checkbox = ttk.Checkbutton(config_frame, text=gpu_text, variable=self.use_gpu)
        self.gpu_checkbox.grid(row=4, column=0, columnspan=2, sticky="w", padx=5, pady=5)
        if not CUDA_AVAILABLE:
            self.gpu_checkbox.config(state="disabled")

        # ============ PHẦN 3: LOG DISPLAY ============
        log_frame = ttk.LabelFrame(self.root, text="Training Log", padding=10)
        log_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            wrap=tk.WORD,
            width=100,
            height=20,
            bg="black",
            fg="white",
            font=("Consolas", 9)
        )
        self.log_text.pack(fill="both", expand=True)
        self.log_text.configure(state='disabled')

        # ============ PHẦN 4: BUTTONS ============
        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill="x", padx=10, pady=10)

        self.start_btn = ttk.Button(button_frame, text="Start Training", command=self.start_training)
        self.start_btn.pack(side="left", padx=5)

        self.stop_btn = ttk.Button(button_frame, text="Stop", command=self.stop_training, state="disabled")
        self.stop_btn.pack(side="left", padx=5)

        ttk.Button(button_frame, text="Clear Log", command=self.clear_log).pack(side="left", padx=5)
        ttk.Button(button_frame, text="Exit", command=self.root.quit).pack(side="right", padx=5)

    def browse_yaml(self):
        """Chọn file data.yaml"""
        filename = filedialog.askopenfilename(
            title="Select data.yaml",
            filetypes=(("YAML files", "*.yaml"), ("All files", "*.*"))
        )
        if filename:
            self.data_yaml_path.set(filename)
            self.log_message(f"✓ Selected: {filename}\n")

    def browse_onnx_dir(self):
        """Chọn thư mục xuất file ONNX"""
        folder = filedialog.askdirectory(title="Select ONNX Output Folder")
        if folder:
            self.onnx_output_dir.set(folder)
            self.log_message(f"✓ ONNX output folder: {folder}\n")

    def log_message(self, message):
        """Thêm message vào log"""
        self.log_text.configure(state='normal')
        self.log_text.insert('end', message)
        self.log_text.see('end')
        self.log_text.configure(state='disabled')

    def clear_log(self):
        """Xóa log"""
        self.log_text.configure(state='normal')
        self.log_text.delete(1.0, 'end')
        self.log_text.configure(state='disabled')

    def get_model_name(self):
        """Tạo tên model dựa vào task và size"""
        task = self.task_type.get()
        size = self.model_size.get()

        if task == "detect":
            return f"yolov8{size}.pt"
        elif task == "segment":
            return f"yolov8{size}-seg.pt"
        else:  # obb
            return f"yolov8{size}-obb.pt"

    def start_training(self):
        """Bắt đầu training trên thread riêng"""
        # Validation
        if not self.data_yaml_path.get():
            messagebox.showerror("Error", "Please select data.yaml file!")
            return

        if not os.path.exists(self.data_yaml_path.get()):
            messagebox.showerror("Error", "data.yaml file not found!")
            return

        if self.is_training:
            messagebox.showwarning("Warning", "Training is already running!")
            return

        # Disable button
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.is_training = True

        # Clear log
        self.clear_log()

        # Start training thread
        training_thread = threading.Thread(target=self.train_model, daemon=True)
        training_thread.start()

    def stop_training(self):
        """Dừng training (chỉ có thể force quit)"""
        if messagebox.askyesno("Confirm", "Force stop training?\nThis may corrupt the model!"):
            self.is_training = False
            self.log_message("\n\n⚠ Training stopped by user!\n")
            self.start_btn.config(state="normal")
            self.stop_btn.config(state="disabled")

    def train_model(self):
        """Hàm training chính chạy trên thread riêng"""
        try:
            # Import YOLO ở đây để không block UI khi khởi động
            from ultralytics import YOLO

            # Thông tin cấu hình
            model_name = self.get_model_name()
            data_yaml = self.data_yaml_path.get()
            epochs = self.epochs.get()
            imgsz = self.img_size.get()

            # Auto-detect device
            import torch
            if self.use_gpu.get() and torch.cuda.is_available():
                device = "0"
            else:
                device = "cpu"
                if self.use_gpu.get():
                    self.log_message("WARNING: GPU selected but CUDA not available. Using CPU instead.\n\n")

            self.log_message("="*80 + "\n")
            self.log_message("YOLO TRAINING STARTED\n")
            self.log_message("="*80 + "\n")
            self.log_message(f"Task Type    : {self.task_type.get().upper()}\n")
            self.log_message(f"Model        : {model_name}\n")
            self.log_message(f"Data Config  : {data_yaml}\n")
            self.log_message(f"Epochs       : {epochs}\n")
            self.log_message(f"Image Size   : {imgsz}\n")
            self.log_message(f"Device       : {device}\n")
            self.log_message("="*80 + "\n\n")

            # Redirect stdout
            sys.stdout = TextRedirector(self.log_text)
            sys.stderr = TextRedirector(self.log_text)

            # STEP 1: Load model
            self.log_message(f"[1/3] Loading pre-trained model: {model_name}...\n")
            model = YOLO(model_name)

            # STEP 2: Train
            self.log_message("[2/3] Starting training...\n\n")
            results = model.train(
                data=data_yaml,
                epochs=epochs,
                imgsz=imgsz,
                device=device,
                project="runs/train",
                name="exp",
                exist_ok=True,
                verbose=True
            )

            # Lưu model đã train
            self.trained_model = model

            # STEP 3: Export ONNX
            self.log_message("\n\n" + "="*80 + "\n")
            self.log_message("[3/3] Exporting to ONNX format...\n")
            self.log_message("="*80 + "\n")

            export_path = model.export(format='onnx', dynamic=False, simplify=True)
            export_path = Path(export_path)

            # Copy ONNX sang thư mục người dùng chọn (nếu có)
            onnx_output_dir = self.onnx_output_dir.get().strip()
            final_onnx_path = export_path
            if onnx_output_dir:
                import shutil
                dest = Path(onnx_output_dir) / export_path.name
                shutil.copy2(export_path, dest)
                final_onnx_path = dest
                self.log_message(f"\nONNX copied to: {dest}\n")

            self.log_message("\n\n" + "="*80 + "\n")
            self.log_message("✓ TRAINING & EXPORT COMPLETED SUCCESSFULLY!\n")
            self.log_message("="*80 + "\n")
            self.log_message(f"Model weights: {model.trainer.best}\n")
            self.log_message(f"ONNX export : {final_onnx_path}\n")
            self.log_message("="*80 + "\n")

            # Restore stdout
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__

            # Mở thư mục kết quả (ưu tiên thư mục ONNX nếu có chọn)
            open_dir = Path(onnx_output_dir) if onnx_output_dir else Path(model.trainer.save_dir)
            self.open_folder(open_dir)

            # Show success message
            self.root.after(0, lambda: messagebox.showinfo(
                "Success",
                f"Training & Export Completed!\n\nResults saved to:\n{model.trainer.save_dir}\n\nONNX file: {final_onnx_path}"
            ))

        except Exception as e:
            # Restore stdout
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__

            error_msg = f"\n\n❌ ERROR: {str(e)}\n"
            self.log_message(error_msg)
            self.root.after(0, lambda: messagebox.showerror("Training Error", str(e)))

        finally:
            self.is_training = False
            self.root.after(0, lambda: self.start_btn.config(state="normal"))
            self.root.after(0, lambda: self.stop_btn.config(state="disabled"))

    def open_folder(self, folder_path):
        """Mở thư mục trong File Explorer"""
        try:
            if sys.platform == "win32":
                os.startfile(folder_path)
            elif sys.platform == "darwin":  # macOS
                subprocess.Popen(["open", folder_path])
            else:  # linux
                subprocess.Popen(["xdg-open", folder_path])
        except Exception as e:
            self.log_message(f"Cannot open folder: {e}\n")


def main():
    root = tk.Tk()
    app = YOLOTrainingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
