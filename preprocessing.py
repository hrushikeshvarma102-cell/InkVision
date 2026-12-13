import cv2
import numpy as np
from PIL import Image


# Convert input image to RGB
def prepare_image(image):

    if image is None:
        return None

    if isinstance(image, dict):
        image = image.get("composite")

    if image is None:
        return None

    if isinstance(image, Image.Image):
        image = image.convert("RGBA")
    else:
        image = Image.fromarray(
            np.asarray(image)
        ).convert("RGBA")

    background = Image.new(
        "RGBA", image.size, "white"
    )

    background.alpha_composite(image)

    return np.array(background.convert("RGB"))


# Detect handwriting region
def detect_handwriting(gray):

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    points = cv2.findNonZero(binary)

    if points is None:
        return None, None

    x, y, w, h = cv2.boundingRect(points)

    return binary, (x, y, w, h)


# CNN Alphabet Preprocessing
def preprocess_cnn(image):

    image = prepare_image(image)

    if image is None:
        return None

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    binary, bounds = detect_handwriting(gray)

    if bounds is None:
        return None

    x, y, w, h = bounds

    cropped = binary[y:y+h, x:x+w]

    scale = 20 / max(w, h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros(
        (28, 28), dtype=np.uint8
    )

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    canvas = canvas.astype("float32") / 255.0

    return canvas.reshape(1, 28, 28, 1)


# TrOCR Word and Text Line Preprocessing
def preprocess_trocr(image):

    image = prepare_image(image)

    if image is None:
        return None

    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    binary, bounds = detect_handwriting(gray)

    if bounds is None:
        return None

    x, y, w, h = bounds

    # Crop handwriting region
    cropped = gray[y:y+h, x:x+w]

    # Maintain aspect ratio
    target_height = 96

    scale = target_height / h

    new_width = max(1, round(w * scale))

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_CUBIC
    )

    resized = cv2.resize(
        cropped,
        (new_width, target_height),
        interpolation=interpolation
    )

    # Add white background padding
    padded = cv2.copyMakeBorder(
        resized,
        20,
        20,
        25,
        25,
        cv2.BORDER_CONSTANT,
        value=255
    )

    # Convert to RGB for TrOCR
    return Image.fromarray(padded).convert("RGB")


# Module Verification
if __name__ == "__main__":

    print("Advanced Preprocessing Module Ready!")
    print("CNN Preprocessing: Enabled")
    print("TrOCR Preprocessing: Enabled")
    print("Aspect Ratio Preservation: Enabled")
    print("Handwriting Cropping: Enabled")
    print("Background Padding: Enabled")