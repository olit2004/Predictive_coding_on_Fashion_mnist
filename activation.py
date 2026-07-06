import numpy as np 


def relu (x):
    """
    ReLU activation.

    f(x) = max(0, x)
    """

    return np.maximum(0.0,x)




def relu_prime(x):
    """
    Derivative of ReLU.

    1 if x > 0
    0 otherwise
    """
    return (x > 0).astype(np.float32)         

def softmax(x):
    """
    Softmax activation over the last dimension (classes).
    """
    # Subtract max for numerical stability
    exps = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exps / np.sum(exps, axis=-1, keepdims=True)
