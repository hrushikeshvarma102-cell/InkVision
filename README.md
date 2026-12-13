# InkVision — AI Handwriting-to-Text Recognition System

**Academic Project Title: Handwritten Alphabet Recognition Using CNN**

InkVision is a deep learning project that converts handwritten English alphabets, words, and sentences into digital text through an interactive Gradio dashboard. It extends a custom CNN alphabet classifier with pretrained Transformer-based OCR and rule-based text formatting.

## Features

- Uppercase English alphabet recognition (A–Z) using a custom CNN.
- Word and sentence recognition using Microsoft TrOCR.
- Normal and cursive handwriting input through a drawing canvas.
- Multiline handwriting recognition using line segmentation.
- Image cropping, resizing, normalization, and background padding.
- Separate recognized and formatted text outputs.
- Capitalization, whitespace cleanup, and basic punctuation formatting.
- Alphabet prediction confidence scores.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Application development |
| TensorFlow / Keras | CNN training and inference |
| PyTorch / Transformers | TrOCR inference |
| OpenCV / NumPy / Pillow | Image preprocessing |
| Pandas / Scikit-learn | Data preparation and evaluation |
| Matplotlib / Seaborn | Performance visualization |
| Gradio | Interactive web dashboard |
| Google Colab / VS Code | Training and local development |
| Git / GitHub | Version control |

## Dataset and Training

Dataset: [A–Z Handwritten Alphabets in CSV Format](https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format).

| Property | Value |
|---|---:|
| Original loaded samples | 372,451 |
| Exact duplicate rows removed | 171,355 |
| Remaining samples | 201,096 |
| Classes | 26 |
| Image dimensions | 28 × 28 × 1 |
| Training samples | 160,876 |
| Validation samples | 20,110 |
| Test samples | 20,110 |

The CNN uses stratified splitting, pixel normalization, class weighting, batch normalization, dropout, early stopping, learning-rate reduction, and model checkpointing.

## System Architecture

```mermaid
flowchart TD
    A[Handwriting Canvas] --> B[Image Preprocessing]
    B --> C{Recognition Mode}
    C -->|Alphabet| D[Custom CNN]
    C -->|Word| E[Pretrained TrOCR]
    C -->|Sentence| F[Line Segmentation]
    F --> E
    D --> G[Recognized Text]
    E --> G
    G --> H[Rule-based Formatting in Sentence Mode]
    H --> I[Formatted Text]
```

## CNN Model Architecture

```text
Input: 28 × 28 × 1
Conv2D (32 filters, ReLU) → Batch Normalization → Max Pooling
Conv2D (64 filters, ReLU) → Batch Normalization → Max Pooling
Flatten → Dense (128, ReLU) → Dropout (0.3)
Dense (26, Softmax)
```

Total parameters: 424,090. Optimizer: Adam. Loss: sparse categorical cross-entropy.

## Model Evaluation

| Metric | Result |
|---|---:|
| Best-checkpoint training accuracy | 99.07% |
| Best-checkpoint validation accuracy | 98.69% |
| Held-out test accuracy | **98.71%** |
| Test loss | 0.0607 |
| Macro precision | 98.17% |
| Macro recall | 98.67% |
| Macro F1-score | 98.42% |
| Weighted F1-score | 98.72% |
| Correct test predictions | 19,851 / 20,110 |

These results apply only to the CNN on the held-out alphabet dataset, not to TrOCR, cursive handwriting, or end-to-end application accuracy. Writer-independent splitting and near-duplicate exclusion have not been established.

### Accuracy and Loss

![Accuracy graph](results/accuracy_graph.png)

![Loss graph](results/loss_graph.png)

### Confusion Matrix

![Confusion matrix](results/confusion_matrix.png)

### Sample Predictions

![Sample predictions](results/sample_predictions.png)

[Classification report](results/classification_report.csv) · [Training history](results/training_history.csv) · [Misclassified images](results/misclassified_images.png)

## Project Structure

```text
InkVision/
├── app.py
├── alphabet_recognizer.py
├── preprocessing.py
├── text_recognizer.py
├── sentence_recognizer.py
├── text_corrector.py
├── test_trocr.py
├── Handwritten_Alphabet_Recognition.ipynb
├── models/
│   └── best_alphabet_model.keras
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

Clone the repository and create a Python 3.12 virtual environment (Windows PowerShell):

```powershell
git clone https://github.com/hrushikeshvarma102-cell/InkVision.git
cd InkVision
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch transformers accelerate sentencepiece
python app.py
```

Open the local address printed in the terminal (typically `http://127.0.0.1:7860`). The first launch requires internet access to download the pretrained `microsoft/trocr-base-handwritten` model (approximately 1.33 GB of weights). CPU inference is supported but may be slower.

Choose Alphabet, Word, or Sentence mode, write on the canvas, and click **Recognize Text**. Review the recognized text and formatted output.

## Known Limitations

- The custom CNN is trained on uppercase English alphabets only.
- TrOCR may misrecognize cursive strokes, uncommon names, and ambiguous handwriting.
- Real-world character and word error rates have not yet been measured systematically.
- Multiline recognition depends on adequate separation between lines.
- Intermittent Gradio canvas PNG decoding errors have been observed.
- Text formatting is rule-based; full spelling and grammar correction is not implemented.

## Future Enhancements

- Fine-tune TrOCR on diverse handwritten and cursive samples.
- Add lowercase alphabet recognition.
- Improve line segmentation and canvas reliability.
- Evaluate Character Error Rate (CER) and Word Error Rate (WER).
- Add optional context-aware spelling and grammar correction and text export.

## Project Status

Functional research prototype with a trained CNN, pretrained TrOCR integration, and local interactive dashboard. Further robustness and real-world accuracy evaluation are planned.

## Author

[GitHub — hrushikeshvarma102-cell](https://github.com/hrushikeshvarma102-cell)
