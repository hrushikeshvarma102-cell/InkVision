import cv2
import numpy as np

from preprocessing import prepare_image
from text_recognizer import recognize_text


def segment_lines(image):

    image = prepare_image(image)

    if image is None:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    projection = np.sum(binary > 0, axis=1)

    active_rows = np.where(projection > 0)[0]

    if len(active_rows) == 0:
        return []

    groups = np.split(
        active_rows,
        np.where(np.diff(active_rows) > 10)[0] + 1
    )

    lines = []

    for group in groups:

        if len(group) < 3:
            continue

        top = max(0, group[0] - 5)
        bottom = min(image.shape[0], group[-1] + 6)

        line_image = image[top:bottom, :]

        lines.append(line_image)

    return lines


def recognize_sentence(image):

    lines = segment_lines(image)

    if not lines:
        return ""

    recognized_lines = []

    for line in lines:

        text = recognize_text(line)

        if text:
            recognized_lines.append(text)

    return " ".join(recognized_lines)


if __name__ == "__main__":
    print("Sentence Recognition Engine Ready!")