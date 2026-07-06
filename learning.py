import numpy as np

from activation import relu_prime


class PCNLearning:

    def __init__(self,
                 network,
                 eta_learning=0.005):

        self.net = network
        self.eta = eta_learning

    def update_generative_weights(self):

        """
        Algorithm 1
        Lines 17-22
        """

        for l in range(len(self.net.layers)):

            layer = self.net.layers[l]

            #
            # delta = ε ⊙ f'(a)
            #

            delta = (
                layer.error
                *
                relu_prime(layer.a)
            )

            # gradient
            # Average over batch
            batch_size = self.net.x[0].shape[0]
            grad = -(delta.T @ self.net.x[l + 1]) / batch_size

            #
            # update
            #

            layer.W -= self.eta * grad

    def update_output_weights(self, target):

        """
        Supervised learning

        y_hat = W_out x3
        """

        from activation import softmax
        
        # prediction
        batch_size = self.net.x[0].shape[0]
        y_hat = self.net.x[3] @ self.net.W_out.T
        p = softmax(y_hat)

        # supervised error
        error = p - target

        # gradient
        grad = (error.T @ self.net.x[3]) / batch_size

        #
        # update
        #

        self.net.W_out -= self.eta * grad

        return p