"""
Step 2: From one perceptron to a small neural network.

Three networks, all built from the same two classes (Layer, Network):

    1. 1 perceptron,  1 layer :  2 inputs -> [1]         learns AND
    2. 2 perceptrons, 1 layer :  2 inputs -> [2]         learns AND and OR at once
    3. 4 perceptrons, 2 layers:  2 inputs -> [3] -> [1]  learns XOR (!)
    4. 7 perceptrons, 3 layers:  2 inputs -> [3] -> [3] -> [1]  also learns XOR

What changed from perceptron.py
-------------------------------
A "neuron" here is the same idea as the perceptron:

    output = activation(w . x + b)

BUT we swap the step function for a sigmoid:

    step(z)    = 1 if z >= 0 else 0       <- jumps, has no slope
    sigmoid(z) = 1 / (1 + e^-z)           <- smooth S-curve between 0 and 1

Why? With several layers we must know "if I nudge this weight a little,
how much does the final error change?" That needs a slope (derivative).
The step function is flat everywhere (slope 0), so it can't tell us.
The sigmoid has a slope everywhere, so we can use backpropagation:
push the error backwards through the layers and adjust every weight.

To read a sigmoid output as a yes/no answer, we round it: >= 0.5 -> 1.
"""

import numpy as np


# --- Activation ---------------------------------------------------------------

def sigmoid(z):
    """Squash any number into the range (0, 1).

    Input:
        z : float or np.array   -- weighted sum(s), any real number
    Output:
        same shape as z, every value between 0 and 1

    Examples:
        sigmoid(0)    -> 0.5      (undecided)
        sigmoid(4)    -> 0.982    (confident "1")
        sigmoid(-4)   -> 0.018    (confident "0")
    """
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_slope(a):
    """Slope of the sigmoid, written in terms of its OUTPUT a = sigmoid(z).

    Handy identity: d/dz sigmoid(z) = a * (1 - a)

    Input:
        a : float or np.array   -- a value that already went through sigmoid
    Output:
        same shape, values between 0 and 0.25

    Examples:
        sigmoid_slope(0.5)   -> 0.25    (steepest point: learning is fastest)
        sigmoid_slope(0.98)  -> 0.0196  (flat: neuron is already sure)
    """
    return a * (1.0 - a)


# --- Layer --------------------------------------------------------------------

class Layer:
    """A row of neurons that all see the same inputs.

    Each neuron has its own weights and bias, so a layer with n_out neurons
    and n_in inputs stores:

        weights : shape (n_out, n_in)   one row per neuron
        biases  : shape (n_out,)        one bias per neuron

    Example: Layer(n_in=2, n_out=3) is three perceptron-style neurons,
    each looking at x1 and x2.
    """

    def __init__(self, n_in, n_out, rng):
        """
        Input:
            n_in  : int  -- how many numbers come into the layer (e.g. 2)
            n_out : int  -- how many neurons the layer has (e.g. 3)
            rng   : np.random.Generator -- for repeatable random weights

        Result (stored on self):
            self.weights -> e.g. [[ 0.27, -0.46],
                                  [ 0.81,  0.39],
                                  [-0.73,  0.64]]     shape (3, 2)
            self.biases  -> [0., 0., 0.]              shape (3,)
        """
        self.weights = rng.uniform(-1, 1, size=(n_out, n_in))
        self.biases = np.zeros(n_out)
        # Filled in by forward(), reused by backprop:
        self.last_input = None
        self.last_output = None

    def forward(self, x):
        """Run every neuron in the layer on the same input.

        Input:
            x : np.array, shape (n_in,)   e.g. [1, 0]
        Output:
            np.array, shape (n_out,)      e.g. [0.57, 0.77, 0.33]

        What happens for each neuron i:
            z_i = weights[i] . x + biases[i]
            a_i = sigmoid(z_i)

        Example (Layer 2 -> 1 with weights [[2, 2]], bias [-3], i.e. an AND):
            forward([1, 1]) -> sigmoid(2 + 2 - 3) = sigmoid( 1) -> [0.73]
            forward([1, 0]) -> sigmoid(2 + 0 - 3) = sigmoid(-1) -> [0.27]
        """
        self.last_input = x
        z = self.weights @ x + self.biases      # all neurons at once
        self.last_output = sigmoid(z)
        return self.last_output


# --- Network ------------------------------------------------------------------

class Network:
    """Layers stacked so one layer's output is the next layer's input.

    Built from a list of sizes:
        Network([2, 1])     -> 2 inputs, 1 output neuron            (1 neuron)
        Network([2, 2])     -> 2 inputs, 2 output neurons           (2 neurons)
        Network([2, 3, 1])  -> 2 inputs, 3 hidden, 1 output neuron  (4 neurons)
        Network([2, 3, 3, 1]) -> 2 inputs, 3 hidden, 3 hidden, 1 output (7 neurons)
    """

    def __init__(self, sizes, learning_rate=0.5, seed=0):
        """
        Input:
            sizes         : list[int]  -- [inputs, layer1, layer2, ...]
            learning_rate : float      -- step size for each weight update
            seed          : int        -- makes runs repeatable

        Result:
            self.layers -> list of Layer objects, one per pair of sizes.
            Network([2, 3, 1]).layers -> [Layer(2->3), Layer(3->1)]
        """
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.learning_rate = learning_rate
        self.layers = [Layer(n_in, n_out, rng) for n_in, n_out in zip(sizes[:-1], sizes[1:])]

    def forward(self, x):
        """Pass the input through every layer in order.

        Input:
            x : np.array, shape (sizes[0],)    e.g. [0, 1]
        Output:
            np.array, shape (sizes[-1],)       e.g. [0.96]  (raw, not rounded)

        For [2, 3, 1]:
            [0, 1] -> hidden layer -> [0.12, 0.98, 0.45] -> output layer -> [0.96]
        """
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def predict(self, x):
        """forward() then round each output to 0 or 1.

        Input:  x, e.g. [0, 1]
        Output: np.array of ints, e.g. [1]      (because 0.96 >= 0.5)
        """
        return (self.forward(x) >= 0.5).astype(int)

    def backward(self, target):
        """Backpropagation for ONE sample. Call right after forward(x).

        Input:
            target : np.array, shape (sizes[-1],)   e.g. [1]
        Output:
            None (side effect: every layer's weights and biases change)

        The idea, from the last layer back to the first:

          1. Output layer: how wrong was each output neuron?
                 delta = (output - target) * slope(output)
             e.g. output 0.30, target 1 -> delta = (0.30 - 1) * 0.21 = -0.147
             (negative delta = "this neuron should have been higher")

          2. Hidden layer: a hidden neuron is blamed in proportion to how
             strongly it is wired to the neurons that were wrong:
                 delta_hidden = (W_next^T . delta_next) * slope(hidden_output)

          3. Update each layer (same shape as the perceptron rule!):
                 weights -= lr * delta (outer) input
                 biases  -= lr * delta
             Compare perceptron.py:  w += lr * (target - pred) * x
        """
        # Step 1: error signal at the output layer.
        out = self.layers[-1].last_output
        delta = (out - target) * sigmoid_slope(out)

        # Walk backwards through the layers.
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]

            # Step 2 (before we change this layer's weights): compute the
            # error signal for the layer BELOW, using the current weights.
            if i > 0:
                below = self.layers[i - 1].last_output
                delta_below = (layer.weights.T @ delta) * sigmoid_slope(below)

            # Step 3: nudge this layer's weights and biases.
            layer.weights -= self.learning_rate * np.outer(delta, layer.last_input)
            layer.biases -= self.learning_rate * delta

            if i > 0:
                delta = delta_below

    def train(self, X, Y, epochs=5000, report_every=1000, verbose=True):
        """Show every sample to the network `epochs` times.

        Input:
            X : np.array, shape (n_samples, sizes[0])
                e.g. [[0,0], [0,1], [1,0], [1,1]]
            Y : np.array, shape (n_samples, sizes[-1])
                e.g. [[0], [1], [1], [0]]          (XOR, one output)
                or   [[0,0], [0,1], [0,1], [1,1]]  (AND and OR, two outputs)
            epochs       : int  -- passes over the data
            report_every : int  -- print the loss this often

        Output:
            list[float] -- loss after each epoch, e.g. [0.26, 0.25, ..., 0.002]

        Loss = mean squared error = average of (output - target)^2.
        0.25 is "coin-flip guessing"; near 0 means the network has it.
        """
        losses = []
        for epoch in range(1, epochs + 1):
            total = 0.0
            for x, y in zip(X, Y):
                out = self.forward(x)
                total += np.mean((out - y) ** 2)
                self.backward(y)
            loss = total / len(X)
            losses.append(loss)
            if verbose and (epoch == 1 or epoch % report_every == 0):
                print(f"  epoch {epoch:5d} | loss {loss:.4f}")
        return losses

    def neuron_count(self):
        """Total neurons, not counting the inputs. [2, 3, 1] -> 4"""
        return sum(self.sizes[1:])


# --- Demo ---------------------------------------------------------------------

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

AND = np.array([[0], [0], [0], [1]])
OR = np.array([[0], [1], [1], [1]])
XOR = np.array([[0], [1], [1], [0]])
AND_OR = np.hstack([AND, OR])       # two targets per row: [AND, OR]


def show_results(net, X, Y, names):
    """Print raw outputs, rounded predictions and whether each is right.

    Input:
        net   : Network (trained)
        X     : inputs, shape (4, 2)
        Y     : targets, shape (4, n_outputs)
        names : list[str], one label per output, e.g. ["AND", "OR"]
    Output:
        None (prints a table like):
          x1 x2 | AND: raw  pred  target
           0  0 |      0.02    0     0   ok
    """
    header = "  x1 x2 |" + "".join(f" {n:>4}: raw  pred tgt     |" for n in names)
    print(header)
    correct = 0
    for x, y in zip(X, Y):
        raw = net.forward(x)
        pred = (raw >= 0.5).astype(int)
        row = f"   {x[0]}  {x[1]} |"
        for r, p, t in zip(raw, pred, y):
            mark = "ok" if p == t else "WRONG"
            row += f"       {r:.2f}  {p}    {t}  {mark:5} |"
        correct += int(np.all(pred == y))
        print(row)
    print(f"  rows fully correct: {correct}/{len(X)}")


def describe(net):
    sizes = " -> ".join(str(s) for s in net.sizes)
    return f"layers {sizes}  ({net.neuron_count()} neuron(s), {len(net.layers)} layer(s))"


if __name__ == "__main__":
    print("\n=== Network 1: 1 perceptron, 1 layer  -> AND ===")
    net1 = Network([2, 1], learning_rate=0.5)
    print(" ", describe(net1))
    net1.train(X, AND, epochs=5000)
    show_results(net1, X, AND, ["AND"])

    print("\n=== Network 2: 2 perceptrons, 1 layer  -> AND + OR together ===")
    net2 = Network([2, 2], learning_rate=0.5)
    print(" ", describe(net2))
    net2.train(X, AND_OR, epochs=5000)
    show_results(net2, X, AND_OR, ["AND", "OR"])
    print("  (Each output neuron is independent: neuron 1 learned AND, neuron 2 learned OR.)")

    print("\n=== For contrast: 1 perceptron, 1 layer -> XOR (should fail) ===")
    net_fail = Network([2, 1], learning_rate=0.5)
    net_fail.train(X, XOR, epochs=5000)
    show_results(net_fail, X, XOR, ["XOR"])

    print("\n=== Network 3: 4 perceptrons, 2 layers  -> XOR ===")
    net3 = Network([2, 3, 1], learning_rate=0.5)
    print(" ", describe(net3))
    net3.train(X, XOR, epochs=10000, report_every=2000)
    show_results(net3, X, XOR, ["XOR"])

    print("\n  What the 3 hidden neurons say for each input (they are the 'new features'):")
    for x in X:
        net3.forward(x)
        hidden = net3.layers[0].last_output
        print(f"   {x} -> hidden {np.round(hidden, 2)} -> output {net3.layers[1].last_output.round(2)}")
    print(
        "\n  The hidden layer bends the problem: it turns x1, x2 into new numbers\n"
        "  where the XOR 1s and 0s CAN be split by one line. The output neuron\n"
        "  then does the same job a single perceptron always did."
    )

    print("\n=== Network 4: 7 perceptrons, 3 layers  -> XOR ===")
    # Two hidden layers: the second hidden layer works on the FIRST hidden
    # layer's outputs, so it can build features out of features.
    # Same Layer / Network classes -- just one more number in the list.
    net4 = Network([2, 3, 3, 1], learning_rate=0.5)
    print(" ", describe(net4))
    net4.train(X, XOR, epochs=10000, report_every=2000)
    show_results(net4, X, XOR, ["XOR"])

    print("\n  Signal flowing through all 3 layers:")
    for x in X:
        net4.forward(x)
        h1 = net4.layers[0].last_output
        h2 = net4.layers[1].last_output
        out = net4.layers[2].last_output
        print(f"   {x} -> hidden1 {np.round(h1, 2)} -> hidden2 {np.round(h2, 2)} -> output {out.round(2)}")
    print(
        "\n  For XOR one hidden layer is already enough; the extra layer gives the\n"
        "  network more weights to work with but is not needed to solve it.\n"
        "  Deeper networks pay off on harder problems, where each layer can\n"
        "  combine the simpler patterns found by the layer before it."
    )
