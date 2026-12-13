import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

model_name = "microsoft/trocr-base-handwritten"

print("Loading TrOCR Processor...")
processor = TrOCRProcessor.from_pretrained(model_name)

print("Loading TrOCR Model...")
model = VisionEncoderDecoderModel.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)
model.eval()

print("TrOCR Model Loaded Successfully")
print("Device:", device)