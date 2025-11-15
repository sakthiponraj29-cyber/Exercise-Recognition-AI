import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
import time

IMG_SIZE = 128
SEQUENCE_LENGTH = 30

CLASSES = ["BenchPress", "BodyWeightSquats", "Lunges", "PushUps", "JumpRope"]

# Load trained model
model = tf.keras.models.load_model("exercise_model.h5")

sequence = []
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(2)
print("Webcam started. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for model
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img_to_array(img) / 255.0
    sequence.append(img)

    print("Frames collected:", len(sequence))

    # Keep only last 30 frames
    if len(sequence) > SEQUENCE_LENGTH:
        sequence.pop(0)

    # If sequence ready → predict
    if len(sequence) == SEQUENCE_LENGTH:
        input_data = np.expand_dims(np.array(sequence), axis=0)
        prediction = model.predict(input_data, verbose=0)

        label = CLASSES[np.argmax(prediction)]

        print("Prediction raw:", prediction)
        print("Predicted class:", label)

        cv2.putText(
            frame,
            f"Prediction: {label}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3,
        )

    cv2.imshow("Exercise Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()