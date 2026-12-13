import string
import numpy as np
import tensorflow as tf
from pathlib import Path
from preprocessing import preprocess_cnn

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_alphabet_model.keras"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

class_names = list(string.ascii_uppercase)


def recognize_alphabet(image):

    processed_image = preprocess_cnn(image)

    if processed_image is None:
        return "Please draw an alphabet.", 0.0

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_index = np.argmax(predictions)

    predicted_letter = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    return predicted_letter, round(confidence, 2)


if __name__ == "__main__":
    print("Alphabet Recognition Engine Ready!")
    print("Total Classes:", len(class_names))