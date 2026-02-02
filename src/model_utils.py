from tensorflow.keras.applications import MobileNetV2 # type: ignore
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout # type: ignore
from tensorflow.keras.models import Model # type: ignore

def build_model(num_classes=5, input_shape=(224,224,3)):
    # Step 1: Load MobileNetV2 (already trained on ImageNet)
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)

    # Step 2: Freeze it so we don’t change its knowledge yet
    for layer in base.layers:
        layer.trainable = False

    # Step 3: Add our custom layers
    x = GlobalAveragePooling2D()(base.output)   # compress features
    x = Dropout(0.3)(x)                         # prevent overfitting
    out = Dense(num_classes, activation="softmax")(x)  # final prediction (5 classes)

    # Step 4: Combine into one model
    model = Model(inputs=base.input, outputs=out)
    return model
