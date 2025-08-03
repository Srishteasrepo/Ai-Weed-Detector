import os
import pandas as pd
from Inference import perform_inference
from Model import load_model

# Update these paths
model_path = "/Users/anishyadav/temp/WeedWatch-Weed-Detection-using-CNN/models/trained-model.h5"
image_directory = "/Users/anishyadav/temp/WeedWatch-Weed-Detection-using-CNN/Dataset/train/non_weed"
output_csv = "batch_predictions.csv"

# Class mapping
class_names = {0: "Non-Weed", 1: "Weed"}

# Load trained model
model = load_model(model_path)

# Prepare list to store results
results = []

# Loop over all image files in the directory
for filename in os.listdir(image_directory):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        image_path = os.path.join(image_directory, filename)
        try:
            prediction = perform_inference(model, image_path)
            predicted_class = prediction.argmax()  # 0 or 1
            confidence = float(prediction[0][predicted_class])
            class_label = class_names[predicted_class]

            results.append({
                "image_filename": filename,
                "predicted_class": class_label,
                "confidence": confidence
            })

            print(f"Processed {filename}: {class_label} (Confidence: {confidence:.2f})")

        except Exception as e:
            print(f"Failed to process {filename}: {e}")

# Save results to CSV
df = pd.DataFrame(results)
df.to_csv(output_csv, index=False)
print(f"\n✅ Batch inference complete. Results saved to: {output_csv}")
