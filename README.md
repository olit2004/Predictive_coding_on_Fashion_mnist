

# Predictive Coding Network (PCN)

A pure **NumPy** implementation of a **Predictive Coding Network (PCN)** for image classification using the **Fashion MNIST** dataset.

Instead of standard backpropagation, this project implements predictive coding, where latent representations are first inferred by minimizing local prediction errors before the network updates its weights.

it is based on the paper Introduction to Predictive Coding Networks for Machine Learning  by Mikko Stenlund [https://arxiv.org/abs/2506.06332]
∗

## Features

* Pure Python and NumPy implementation
* Predictive Coding inference
* Local weight updates
* Mini-batch training
* Fashion MNIST classification
* Model serialization

## Network Architecture

```
Input (784)
    ↓
Latent (1000)
    ↓
Latent (500)
    ↓
Output (10)
```

## Project Structure

```
main.py         # Entry point
network.py      # Network architecture
layer.py        # Layer implementation
inference.py    # Predictive Coding inference
learning.py     # Weight update rules
training.py     # Training loop
activation.py   # Activation functions
```

## Installation

Install the required dependency:

```bash
pip install numpy
```

Download the Fashion MNIST binary files and place them inside an `archive/` directory:

```
archive/
├── train-images-idx3-ubyte
├── train-labels-idx1-ubyte
├── t10k-images-idx3-ubyte
└── t10k-labels-idx1-ubyte
```

## Usage

Run the training script:

```bash
python main.py
```

During training, the program reports the training loss, training accuracy, and test accuracy after each epoch. The trained model is saved as `pcn_model.pkl`.

## License

This project is intended for educational and research purposes.
