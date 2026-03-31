# Deep Learning Assignment: FCNN & CNN on MNIST with Overfitting Analysis

## 1. Overview
This project implements a Fully Connected Neural Network (FCNN) and a Convolutional Neural Network (CNN) in PyTorch to classify the MNIST digit dataset. The implementations draw inspiration from Aladdin Persson's standard PyTorch tutorials. 
The study consists of two distinct phases:
1. **Normal Training Phase**: Training the networks on the correctly labeled MNIST dataset to establish baseline accuracies.
2. **Memorization / Overfitting Phase**: Deliberately assigning completely random labels (0-9) to the training images and observing if the network can "memorize" these erroneous labels—effectively forcing pure overfitting.

## 2. Model Architectures
- **FCNN**: A simple network containing one hidden layer with 50 neurons. The parameter count is extremely low (~40k parameters).
- **CNN**: A small 2-layer Convolutional Neural Network with 8 and 16 channels, using max-pooling (2x2), followed by a final dense layer. Parameter count is around ~9k.

## 3. Hyperparameters
Both models utilized their respective standard hyperparameters as specified in the original tutorial code:
- **CNN Learning Rate**: `3e-4` (Karpathy's constant)
- **FCNN Learning Rate**: `0.001`
- **Batch Size**: `64`
- **Optimizer**: `Adam`
- **Loss Function**: `CrossEntropyLoss` 

## 4. Phase 1: Normal Training (Correct Labels)
In this phase, we trained both models for **5 epochs** on the standard `60,000` MNIST training samples. 
As shown in the output graph `plots/normal_training.png`, the models rapidly converged:
- **CNN** quickly captured the spatial patterns and reached >96% train/test accuracy.
- **FCNN** similarly attained high performance around >95% accuracy.
Because the true labels have structural correlation with the input pixels, the networks efficiently generalized without needing extreme parameter capacity.

## 5. Phase 2: Memorization and Overfitting (Shuffled Labels)
In this phase, the goal was to completely randomize the `target` labels of our training set with integers ranging from 0 to 9.

### The Problem of "Model Capacity"
During initial experimentation with 60,000 randomized labels, we observed that training accuracies stagnated around `~10-13%` (marginally better than random guessing) even after 15 epochs. 
When labels are entirely random, there are *no visible patterns* connecting the input image (e.g., a "3") to its newly assigned label (e.g., a "7"). Therefore, the network is forced to explicitly *memorize* every single pixel configuration to answer correctly. 
Because our architectures were simple (e.g., FCNN with only 50 hidden neurons), they completely lacked the internal "capacity" (degrees of freedom/parameters) to perfectly shatter/memorize 60,000 distinct, uncorrelated noise pairings. 

### The Solution: Expanding Model Capacity
To explicitly demonstrate overfitting without restricting the dataset size, we dramatically increased the parameter counts specifically for the shuffled training phase (`train_shuffled.py`). We introduced `LargerNN` and `LargerCNN`:
- **LargerNN (FCNN)**: Expanded the hidden layer from 50 to 2000 neurons, leaping from ~40k parameters to ~1.5 Million parameters.
- **LargerCNN**: Expanded convolutional channels to 32 and 128, and introduced a 1024-node wide fully connected layer.
By scaling the capacity to millions of parameters, the neural networks acquired enough internal representation power to purely rote-memorize all 60,000 arbitrary noise mappings.

### Results Overview
As evidenced by the visual findings in `plots/shuffled_training.png`, the oversized models successfully memorized the noise across 50 epochs:
- **Training Accuracy**: Climbed significantly! By the 50th epoch, the highly-parameterized LargerCNN successfully rote-memorized the randomized targets to reach **~97.60%** training accuracy. The LargerFCNN similarly memorized the disjointed data to reach **~73.55%**. 
- **Training Loss**: Exhibited a steady and prominent decline (nearing ~0.08 for CNN) throughout the 50 epochs, indicating successful structural convergence on purely random noise.
- **Test Accuracy**: Crashed and remained utterly stagnant around **~9.5% - 10.5%** (random guessing chance for 10 classes). 
This behavior perfectly illustrates how massively over-parameterized models can essentially "memorize" enormous datasets, but fail entirely at generalizing if there are no true underlying correlations (as explicitly proven by the 10% test accuracy).

## 6. Conclusion
This assignment successfully demonstrated the relationship between dataset patterns, labels, and neural network capacity. While relatively small neural networks are entirely capable of learning genuine visual correlations in a broad dataset such as MNIST, they require mathematically stringent conditions—such as an artificially restricted parameter-to-sample ratio—to explicitly memorize random noise.
