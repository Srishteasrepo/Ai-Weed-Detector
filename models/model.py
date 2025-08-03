import pandas as pd
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

# Paths
image_data_dir = "/Users/anishyadav/temp/WeedWatch-Weed-Detection-using-CNN/Dataset/train_images "
labels_csv_path = "/Users/anishyadav/temp/WeedWatch-Weed-Detection-using-CNN/Dataset/labels_old.csv"

# Image Settings
image_size = (128, 128)

# Load and preprocess images
image_filenames = sorted(os.listdir(image_data_dir))
image_data = []
for filename in image_filenames:
    image_path = os.path.join(image_data_dir, filename)
    image = cv2.imread(image_path)
    if image is None:
        continue
    image = cv2.resize(image, image_size)
    image = image.astype("float32") / 255.0  # Normalize
    image_data.append(image)

image_data = np.array(image_data)

# Load and align labels
labels_data = pd.read_csv(labels_csv_path)
valid_filenames = pd.DataFrame({"image_filename": image_filenames})

print("Sample label filenames:", labels_data["image_filename"].head())
print("Sample loaded filenames:", valid_filenames["image_filename"].head())
# Normalize filenames in CSV
labels_data["image_filename"] = labels_data["image_filename"].apply(lambda x: os.path.basename(x).strip().lower())

# Normalize loaded filenames
image_filenames = [f.strip().lower() for f in os.listdir(image_data_dir)]
valid_filenames = pd.DataFrame({"image_filename": image_filenames})


combined_data = pd.merge(labels_data, valid_filenames, on="image_filename")

if combined_data.empty:
    print("❌ Error: No matching filenames found between labels and images.")
    exit()


X = image_data
y = to_categorical(combined_data["label"])  # Assuming labels are 0 or 1

print(f"Number of images: {X.shape[0]}")
print(f"Number of labels: {y.shape[0]}")
print(combined_data.head())
missing_labels = set(image_filenames) - set(labels_data["image_filename"])
print(f"Missing labels for {len(missing_labels)} images")

# Filter out images that have corresponding labels
valid_filenames = valid_filenames[valid_filenames["image_filename"].isin(labels_data["image_filename"])]

# Now, recreate the image_data array and labels array based on valid filenames
valid_images = []
valid_labels = []

for filename in valid_filenames["image_filename"]:
    image_path = os.path.join(image_data_dir, filename)
    image = cv2.imread(image_path)
    if image is None:
        continue
    image = cv2.resize(image, image_size)
    image = image.astype("float32") / 255.0  # Normalize
    valid_images.append(image)

valid_images = np.array(valid_images)

# Merge the valid filenames with labels
valid_labels_data = labels_data[labels_data["image_filename"].isin(valid_filenames["image_filename"])]

# Align the labels with the valid images
valid_labels = to_categorical(valid_labels_data["label"])

# Now, `valid_images` and `valid_labels` should have the same length
print(f"Valid images: {valid_images.shape[0]}")
print(f"Valid labels: {valid_labels.shape[0]}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(valid_images, valid_labels, test_size=0.2, random_state=42)


# Compute class weights to handle imbalanc
y_labels = np.argmax(y_train, axis=1)
class_weights = class_weight.compute_class_weight(class_weight="balanced", classes=np.unique(y_labels), y=y_labels)
class_weights_dict = dict(enumerate(class_weights))

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    vertical_flip=True
)
datagen.fit(X_train)

# CNN Model
model = Sequential([
    Conv2D(128, kernel_size=(3, 3), activation="relu", input_shape=(128, 128, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, kernel_size=(3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(32, kernel_size=(3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(2, activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

# Train model
model.fit(
    datagen.flow(X_train, y_train, batch_size=16),
    epochs=100,
    validation_data=(X_test, y_test),
    class_weight=class_weights_dict
)

# Evaluate
score = model.evaluate(X_test, y_test, verbose=0)
print("Test loss:", score[0])
print("Test accuracy:", score[1])


from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Predict on test set
y_pred_probs = model.predict(X_test)
y_pred = y_pred_probs.argmax(axis=1)
y_true = y_test.argmax(axis=1)

# Accuracy
acc = accuracy_score(y_true, y_pred)
# Precision
prec = precision_score(y_true, y_pred)
# Recall
rec = recall_score(y_true, y_pred)
# F1 Score
f1 = f1_score(y_true, y_pred)

print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")

# Optional: Full classification report
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=["Non-Weed", "Weed"]))

# Save the model
model.save("trained-model.h5")
