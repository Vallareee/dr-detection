import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from model_utils import build_model

# ------------------------------
#  CONFIGURATION
# ------------------------------
DATA_DIR = "data/raw"
MODEL_PATH = "models/dr_model.h5"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10  # initial training epochs
FINE_TUNE_EPOCHS = 5  # fine-tuning epochs
LR = 1e-4

# ------------------------------
#  DATA GENERATORS
# ------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=(0.8, 1.2)
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    subset="validation"
)

# ------------------------------
#  COMPUTE CLASS WEIGHTS
# ------------------------------
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(class_weights))
print("✅ Computed class weights:", class_weights)

# ------------------------------
#  BUILD & COMPILE MODEL
# ------------------------------
model = build_model(num_classes=5)
model.compile(
    optimizer=Adam(LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ------------------------------
#  CALLBACKS
# ------------------------------
os.makedirs("models", exist_ok=True)
checkpoint = ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True)
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)

# ------------------------------
#  TRAIN MODEL (Stage 1)
# ------------------------------
print("🚀 Starting initial training...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)

print("✅ Initial training complete. Model saved at:", MODEL_PATH)

# ------------------------------
#  FINE-TUNING (Stage 2)
# ------------------------------
print("\n🔧 Starting fine-tuning...")

# Unfreeze last 30 layers for deeper learning
for layer in model.layers[-30:]:
    layer.trainable = True

# Re-compile with a smaller learning rate
model.compile(
    optimizer=Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_ft = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr]
)
import pickle

with open("models/history.pkl", "wb") as f:
    pickle.dump({
        "initial": history.history,
        "fine_tune": history_ft.history
    }, f)


print("🎯 Fine-tuning complete. Model saved at:", MODEL_PATH)
