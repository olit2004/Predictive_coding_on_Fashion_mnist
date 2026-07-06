import numpy as np
from activation import relu, relu_prime


class PCNInference:
    """
    Implements Algorithm 
    Latent variable inference in a predictive coding network.
    """

    def __init__(self, network, eta_infer=0.05, T_infer=50):
        self.net = network
        self.eta = eta_infer
        self.T = T_infer



    def run(self, x0):
        """
        Runs inference for a single input image x0.

        Returns:
            inferred latent states x[1], x[2], x[3]
        """

        # Clamp input (layer 0)
        self.net.x[0] = x0

        # Initialize latents (already defined in network)
        # self.net.x[1], x[2], x[3] already random

        L = 3  # number of latent layers (1..3)


        # INFERENCE LOOP 
        for t in range(self.T):

            # FORWARD PASS: compute predictions and errors
            for l in range(L):

                x_top = self.net.x[l + 1]
                x_bottom = self.net.x[l]

                layer = self.net.layers[l]

                # preactivation
                layer.a = x_top @ layer.W.T

                # prediction
                layer.x_hat = relu(layer.a)

                # prediction error
                layer.error = x_bottom - layer.x_hat

      
            # LATENT UPDATE: gradient descent on x
       
            for l in range(1, L + 1):

                # prediction error from the layer where x[l] is the bottom variable
                if l < L:
                    eps_l = self.net.layers[l].error
                else:
                    eps_l = 0.0
                    
                # feedback from the layer where x[l] is the top variable
                layer_below = self.net.layers[l - 1]
                W_below = layer_below.W
                a_below = layer_below.a
                eps_below = layer_below.error

                feedback = (
                    (relu_prime(a_below) * eps_below) @ W_below
                )

                # gradient wrt latent variable x^(l)
                g_x = eps_l - feedback

                # update latent state
                self.net.x[l] -= self.eta * g_x

        # return final inferred latents
        return self.net.x[1], self.net.x[2], self.net.x[3]