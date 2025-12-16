# CIFAR-10 Image Classification

This project implements a Convolutional Neural Network (CNN) for classifying images from the CIFAR-10 dataset using PyTorch.

## Project Structure

- `ImageClassification.py`: Main script containing the complete implementation
- `requirements.txt`: Python dependencies
- `README.md`: This file

## Setup

1. Create a virtual environment (recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the main script:

```bash
python ImageClassification.py
```

The script will:

1. Load and preprocess the CIFAR-10 dataset
2. Train a CNN model
3. Evaluate the model on the test set
4. Generate training/validation plots
5. Show sample misclassified images

## Model Architecture

The model consists of:

- 3 Convolutional blocks (Conv2D + BatchNorm + ReLU + MaxPool)
- 2 Fully connected layers
- Dropout for regularization
- Cross-Entropy loss with Adam optimizer
- Learning rate scheduling with StepLR

## Training

- Batch size: 64
- Learning rate: 0.001
- Epochs: 20
- Optimizer: Adam
- Loss: Cross Entropy
- Learning Rate Scheduler: StepLR (step_size=7, gamma=0.1)

## Results

After training, the script will display:

- Training/validation loss and accuracy curves
- Test accuracy
- Sample misclassified images

## Improvements

The implementation includes:

- Data augmentation (random horizontal flips and normalization)
- Learning rate scheduling
- Model checkpointing
- Misclassified examples visualization

# Image-Classification

## Dataset

CIFAR-10 dataset is not included due to GitHub size limits.
Download from: https://www.cs.toronto.edu/~kriz/cifar.html
