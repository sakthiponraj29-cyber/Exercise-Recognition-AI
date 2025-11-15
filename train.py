import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, LSTM, TimeDistributed
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import load_img, img_to_array

FRAME_PATH = "frames"
IMG_SIZE = 128
SEQUENCE_LENGTH = 30

CLASSES = ["BenchPress", "BodyWeightSquats", "Lunges", "PushUps", "JumpRope"]
CLASS_INDEX = {cls: i for i, cls in enumerate(CLASSES)}

# -------------------------------------------------------
# Load frames from folder into NumPy array
# -------------------------------------------------------
def load_video_frames(video_folder):
    frames = []
    for i in range(SEQUENCE_LENGTH):
        img_path = os.path.join(video_folder, f"{i}.jpg")
        if not os.path.exists(img_path):
            break

        img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
        img = img_to_array(img) / 255.0
        frames.append(img)

    if len(frames) != SEQUENCE_LENGTH:
        return None

    return np.array(frames)


# -------------------------------------------------------
# Load dataset (X, y)
# -------------------------------------------------------
def load_dataset(split):
    X, y = [], []

    for cls in CLASSES:
        class_folder = os.path.join(FRAME_PATH, split, cls)

        for video_name in os.listdir(class_folder):
            video_folder = os.path.join(class_folder, video_name)
            frames = load_video_frames(video_folder)

            if frames is None:
                continue

            X.append(frames)
            y.append(CLASS_INDEX[cls])

    return np.array(X), np.array(y)


print("Loading training data...")
X_train, y_train = load_dataset("train")

print("Loading validation data...")
X_val, y_val = load_dataset("val")

print("Dataset ready!")
print("Train samples:", len(X_train))
print("Validation samples:", len(X_val))

# -------------------------------------------------------
# Build Model (MobileNet + LSTM)
# -------------------------------------------------------
feature_extractor = MobileNetV2(
    weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

model = Sequential([
    TimeDistributed(feature_extractor),
    TimeDistributed(GlobalAveragePooling2D()),
    LSTM(64),
    Dense(64, activation="relu"),
    Dense(len(CLASSES), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------------------------------
# Train model
# -------------------------------------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=2
)

model.save("exercise_model.h5")

print("Model training completed! Saved as exercise_model.h5")
