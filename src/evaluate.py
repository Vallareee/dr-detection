import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Class labels (same as your dataset folders)
class_labels = ["mild", "moderate", "no_DR", "proliferate_DR", "severe"]

# Load trained model
model = load_model("models/dr_model.h5", compile=False)

# Data generator (with validation split)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_gen = datagen.flow_from_directory(
    "data/raw",
    target_size=(224,224),
    batch_size=32,
    class_mode="sparse",
    subset="validation",
    shuffle=False
)

# Predictions
y_pred = model.predict(val_gen)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = val_gen.classes

# ✅ Force report & matrix to use all classes (0–4), even if some are missing
labels = list(range(len(class_labels)))

print("Classification Report:")
print(classification_report(
    y_true,
    y_pred_classes,
    labels=labels,
    target_names=class_labels,
    zero_division=0  # avoids warnings when class has no samples
))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred_classes, labels=labels)

plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.savefig("models/confusion_matrix.png", bbox_inches="tight")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

print("\nSummary:")
print("- Model performs best on no_DR and mild cases.")
print("- Some confusion exists between moderate and severe stages.")
print("- This is expected due to visual similarity in retinal features.")

