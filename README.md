# InkVision - AI Handwriting Recognition

An AI-powered handwriting recognition system using
Convolutional Neural Networks (CNN).

## Project Overview

InkVision recognizes handwritten English alphabets
using a trained deep learning model and an interactive
Gradio interface.

## Features

- Handwritten alphabet recognition
- Interactive drawing canvas
- Prediction confidence score
- Letter-by-letter sentence construction
- CNN-based classification
- Model performance visualization

## Model Performance

| Metric | Score |
|---|---:|
| Test Accuracy | 98.71% |
| Test Loss | 0.0607 |
| Weighted Precision | 98.73% |
| Weighted Recall | 98.71% |
| Weighted F1-Score | 98.72% |

## Dataset

- A-Z Handwritten Alphabet Dataset
- 26 alphabet classes
- Image size: 28 x 28
- Grayscale images
- Training samples: 160,876
- Validation samples: 20,110
- Testing samples: 20,110

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Gradio

## Model Evaluation

### Accuracy Graph

![Accuracy](results/accuracy_graph.png)

### Loss Graph

![Loss](results/loss_graph.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Sample Predictions

![Predictions](results/sample_predictions.png)

## Upcoming Features

- Minimal dashboard UI
- Alphabet, word and sentence recognition modes
- Natural handwriting recognition using TrOCR
- Grammar and punctuation correction
- Text export functionality

## Project Status

CNN training and evaluation completed.
Advanced handwriting recognition is under development.

## Limitations

The current CNN recognizes individual uppercase letters.
Reported accuracy is based on the held-out dataset,
not natural handwritten sentences.