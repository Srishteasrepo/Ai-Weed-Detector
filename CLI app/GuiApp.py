import ttkbootstrap as tb
from ttkbootstrap.constants import *
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from Inference import perform_inference
from Model import load_model
import os

# Load the model once
MODEL_PATH = "/Users/anishyadav/temp/WeedWatch-Weed-Detection-using-CNN/models/trained-model.h5"
model = load_model(MODEL_PATH)

class WeedWatchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🌿 WeedWatch - Smart Weed Detector")
        self.root.geometry("800x800")
        self.style = tb.Style("darkly")
        self.image_path = None
        self.img_tk = None

        # Heading
        tb.Label(
            root, text="WeedWatch - Smart Weed Detector 🌱",
            font=("Helvetica", 20, "bold"), bootstyle="info"
        ).pack(pady=20)

        # Image / video display
        self.img_label = tb.Label(root)
        self.img_label.pack(pady=10)

        # Buttons
        self.upload_image_btn = tb.Button(
            root, text="📂 Upload Image", bootstyle="primary-outline", width=20,
            command=self.upload_image
        )
        self.upload_image_btn.pack(pady=5)

        self.upload_video_btn = tb.Button(
            root, text="🎥 Upload Video", bootstyle="info-outline", width=20,
            command=self.upload_video
        )
        self.upload_video_btn.pack(pady=5)

        self.predict_button = tb.Button(
            root, text="🔍 Predict Image", bootstyle="success", width=20,
            command=self.predict
        )
        self.predict_button.pack_forget()

        self.result_label = tb.Label(root, text="", font=("Helvetica", 16))
        self.result_label.pack(pady=10)

    def upload_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if path:
            self.image_path = path
            img = Image.open(path).resize((400, 400))
            self.img_tk = ImageTk.PhotoImage(img)
            self.img_label.config(image=self.img_tk)
            self.result_label.config(text="")
            self.predict_button.pack(pady=10)

    def predict(self):
        if not self.image_path:
            self.result_label.config(text="⚠️ Please upload an image.", bootstyle="danger")
            return
        preds = perform_inference(model, self.image_path)
        label = "🌱 Weed" if preds[0][1] > preds[0][0] else "✅ Non-Weed"
        color = "success" if label == "✅ Non-Weed" else "warning"
        self.result_label.config(text=f"Prediction: {label}", bootstyle=color)

    def upload_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi")])
        if path:
            self.process_video(path)

    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        output_path = "detected_output.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Simulated detection by splitting frame into patches
            boxes = self.sliding_window_detect(frame)

            # Draw boxes
            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, "Weed", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Initialize writer
            if out is None:
                h, w, _ = frame.shape
                out = cv2.VideoWriter(output_path, fourcc, 20.0, (w, h))

            out.write(frame)
            cv2.imshow('Weed Detection Video', frame)
            if cv2.waitKey(1) == 27:
                break

        cap.release()
        out.release()
        cv2.destroyAllWindows()

    def sliding_window_detect(self, frame, win_size=128, step=64):
        boxes = []
        h, w, _ = frame.shape
        for y in range(0, h - win_size, step):
            for x in range(0, w - win_size, step):
                patch = frame[y:y + win_size, x:x + win_size]
                patch_resized = cv2.resize(patch, (128, 128)).astype("float32") / 255.0
                patch_input = np.expand_dims(patch_resized, axis=0)
                preds = model.predict(patch_input, verbose=0)
                if preds[0][1] > 0.8:  # confident weed detection
                    boxes.append((x, y, win_size, win_size))
        return boxes

# Launch GUI
if __name__ == "__main__":
    app = tb.Window(themename="darkly")
    WeedWatchApp(app)
    app.mainloop()
