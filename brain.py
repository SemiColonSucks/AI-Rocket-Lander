# brain.py
import numpy as np

class NeuralNetwork:
    def __init__(self, input_size=8, hidden_size=28, output_size=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.W1 = np.random.randn(input_size, hidden_size).astype(np.float32) * 0.3
        self.b1 = np.zeros(hidden_size, dtype=np.float32)

        self.W2 = np.random.randn(hidden_size, output_size).astype(np.float32) * 0.3
        self.b2 = np.zeros(output_size, dtype=np.float32)

    def forward(self, state: np.ndarray):
        """8 inputs -> 28 hidden -> 2 outputs: (main_thrust, turn)."""
        h = np.tanh(state @ self.W1 + self.b1)
        out = np.tanh(h @ self.W2 + self.b2)

        main_thrust = bool(out[0] > 0.0)
        turn = float(out[1])
        return main_thrust, turn

    def clone(self):
        copy_net = NeuralNetwork(self.input_size, self.hidden_size, self.output_size)
        copy_net.W1 = self.W1.copy()
        copy_net.b1 = self.b1.copy()
        copy_net.W2 = self.W2.copy()
        copy_net.b2 = self.b2.copy()
        return copy_net

    def save(self, filepath="best_rocket_brain.npz"):
        np.savez(filepath, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, filepath="best_rocket_brain.npz"):
        data = np.load(filepath)
        w1 = data["W1"].astype(np.float32)
        if w1.shape[0] == 7 and self.input_size == 8:
            # Pad 8th wind row with zeros if loading an older 7-input brain
            w1 = np.vstack([w1, np.zeros((1, w1.shape[1]), dtype=np.float32)])
        self.W1 = w1
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)