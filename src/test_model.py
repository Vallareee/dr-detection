import numpy as np
import os
import random
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.preprocessing import image # type: ignore

# Load the trained model
model = load_model("models/dr_model.h5",compile=False)

# Picking a random image from the class 'no_DR' 
BASE_DIR = "data/raw/no_DR"  
img_file = random.choice(os.listdir(BASE_DIR))
img_path = os.path.join(BASE_DIR, img_file)

print("Testing image:", img_path)

img = image.load_img(img_path, target_size=(224,224))

# Convert to array
x = np.array(img) / 255.0
x = np.expand_dims(x, axis=0)  

# Predict
preds = model.predict(x)
pred_class = np.argmax(preds)

print("Predicted class index:", pred_class)
print("Prediction probabilities:", preds)
