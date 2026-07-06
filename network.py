import numpy as np

from layer import PredictiveCodingLayer


class PredictiveCodingNetwork:
    def __init__(self):
        

        self.sizes = [

            784,

            1000,

            500,

            10
        ]

        # Generative layers
        

        self.layers=[


            PredictiveCodingLayer(1000, 784),

            PredictiveCodingLayer(500, 1000),

            PredictiveCodingLayer(10, 500)



        ]


        limit = np.sqrt(6 / (10 + 10))

        self.W_out = np.random.uniform(
            -limit,
            limit,
            size=(10, 10)
        ).astype(np.float32)

        #
        # Latent variables
        #

        self.x = [

            None,

            None,

            None,

            None

        ]

    def initialize_latents(self, x0):
        """
        Algorithm 1

        
            Clamp input

        
            Initialize latent variables
        """

        #
        # Clamp input
        #
        
        batch_size = x0.shape[0]

        self.x[0] = x0.astype(np.float32)

        #
        # Random latent variables
        #

        self.x[1] = np.random.normal(
            0,
            0.01,
            size=(batch_size, 1000)
        ).astype(np.float32)

        self.x[2] = np.random.normal(
            0,
            0.01,
            size=(batch_size, 500)
        ).astype(np.float32)

        self.x[3] = np.random.normal(
            0,
            0.01,
            size=(batch_size, 10)
        ).astype(np.float32)    