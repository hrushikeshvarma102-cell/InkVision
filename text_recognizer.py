import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from preprocessing import preprocess_trocr

MODEL_NAME = "microsoft/trocr-base-handwritten"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading TrOCR Engine...")

processor = TrOCRProcessor.from_pretrained(MODEL_NAME)

model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()


def recognize_text(image):

    processed_image = preprocess_trocr(image)

    if processed_image is None:
        return ""

    pixel_values = processor(
        images=processed_image,
        return_tensors="pt"
    ).pixel_values.to(device)

    with torch.inference_mode():

        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=128,
            num_beams=4
        )

    recognized_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return recognized_text.strip()


if __name__ == "__main__":

    print("Text Recognition Engine Ready!")
    print("Device:", device)