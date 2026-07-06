from inference import PCNInference
from learning import PCNLearning


class Trainer:

    def __init__(self, network):

        self.network = network

        self.inference = PCNInference(network)

        self.learning = PCNLearning(network)

    def train_step(self, images, targets):
        self.network.initialize_latents(images)
        self.inference.run(images)
        self.learning.update_generative_weights()
        prediction = self.learning.update_output_weights(targets)
        return prediction

    def evaluate_step(self, images):
        from activation import softmax
        self.network.initialize_latents(images)
        self.inference.run(images)
        y_hat = self.network.x[3] @ self.network.W_out.T
        prediction = softmax(y_hat)
        return prediction