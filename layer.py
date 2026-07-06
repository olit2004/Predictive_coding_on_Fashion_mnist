import numpy as np 


class PredictiveCodingLayer:
    """
    Represents one generative connection

    x(l+1)
        ↓
        W
        ↓
    a(l)
        ↓
      ReLU
        ↓
    x_hat(l)

    together with all intermediate values.
    """
    def __init__(self , input_size,output_size):


        # W(l)
        #
        # Shape:
        # output_size × input_size
        #
        # Example:
        #
        # 3072 x 1000
        #

        limit = np.sqrt(6 / (input_size + output_size))

        self.W = np.random.uniform(
            -limit,
            limit,
            size=(output_size, input_size)
        ).astype(np.float32)


        self.a=None  # preactivation
        self.x_hat = None # hidden variables of the layer 
        self.error=None # epsilon 