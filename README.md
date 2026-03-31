# MNIST Memorization and Overfitting Experiment

This repository contains a PyTorch implementation of a Fully Connected Neural Network (FCNN) and a Convolutional Neural Network (CNN) tested on the MNIST dataset. The primary goal of this project is to explore model capacity, generalization, and pure memorization (overfitting) by training networks on both correct and deliberately corrupted (shuffled) labels.

The base architectures are inspired by Aladdin Persson's PyTorch tutorials.

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Experimental Findings](#experimental-findings)

## Overview
The project is divided into two main experiments:
1. **Normal Training (`train_normal.py`)**: Models are trained on the standard MNIST dataset with correct labels to establish a baseline for learning and generalization capabilities.
2. **Memorization / Shuffled Training (`train_shuffled.py`)**: The training targets (labels) for all 60,000 images are completely randomized (0-9). The models' capacities are massively scaled up (`LargerNN` and `LargerCNN`) to observe if they can successfully "memorize" the pure noise while predictably failing on the test set.

## Project Structure
- `models.py`: Contains the base PyTorch architectures (`NN` and `CNN`) mirroring Aladdin Persson's tutorial structures.
- `train_normal.py`: Training pipeline using the correct MNIST dataset.
- `train_shuffled.py`: Training pipeline containing the scaled-up models (`LargerNN` and `LargerCNN`) and the randomized label logic.
- `utils.py`: Utility functions for generating Matplotlib graphs for loss and accuracy metrics.
- `requirements.txt`: Python package dependencies.
- `assignment_report.md`: A detailed report analyzing the hyperparameter choices, model capacities, and the overfitting phenomenon observed during the experiments.
- `plots/`: Directory where the training result graphs are saved.

## Installation
1. Clone the repository to your local machine:
   ```bash
   git clone <your-repo-url>
   cd deep-learning-hw
   ```
2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   # On Windows:
   .\\venv\\Scripts\\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: If you plan to use an NVIDIA GPU, ensure you install the appropriate CUDA variant of PyTorch.*

## Usage
To run the standard training pipeline with correct labels:
```bash
python train_normal.py
```
This will train the models for 5 epochs and save a performance graph in `plots/normal_training.png`.

To run the memorization experiment with randomized labels and heavily parameterized models:
```bash
python train_shuffled.py
```
This will train the scaled-up models for 50 epochs and save the resulting graph in `plots/shuffled_training.png`.

## Experimental Findings
- **Normal Protocol**: Small parameter networks (~40k params for FCNN, ~9k for CNN) quickly converged, achieving >95% accuracy on both training and test sets, proving they can efficiently generalize when underlying patterns exist.
- **Shuffled Protocol**: When target labels are entirely random, a network cannot discover meaningful patterns and must resort to rote memorization. Our standard models failed to memorize the 60,000 data points due to insufficient capacity. However, by introducing `LargerCNN` (with expanded channels and an extra dense layer) and `LargerNN` (~1.5M parameters), the networks acquired the representational power to successfully map the noise, driving training accuracy up to **~97.6%**. Consequently, Test Accuracy plummeted to **~10%** (the baseline for 10-class random guessing), providing a clear textbook demonstration of total overfitting. 

For a more comprehensive breakdown, please refer to the `assignment_report.md`.
