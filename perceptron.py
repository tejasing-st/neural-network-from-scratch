"""
Step 1: A single perceptron, written for clarity (not speed).

A perceptron takes some inputs, multiplies each by a weight, adds a bias,
and outputs 1 if the total is >= 0, otherwise 0.

    output = step(w1*x1 + w2*x2 + ... + b)

Learning rule (Rosenblatt, 1958):
    error  = target - prediction        # -1, 0 or +1
    w_i   += learning_rate * error * x_i
    b     += learning_rate * error

If the prediction is right, error = 0 and nothing changes.
If it is wrong, the weights are nudged toward the right answer.
"""

import numpy as np


def step(z):
    """Activation function: fire (1) if z >= 0, else stay quiet (0).

    Input:
        z : float   -- the weighted sum (w . x + b), any real number
    Output:
        int         -- 0 or 1

    Examples:
        step(0.01)  -> 1
        step(0.0)   -> 1
        step(-0.13) -> 0
    """
    return 1 if z >= 0 else 0


class Perceptron:
    def __init__(self, n_inputs, learning_rate=0.1, seed=0):
        """Create a perceptron with random starting weights.

        Input:
            n_inputs      : int    -- how many inputs each sample has (2 for x1, x2)
            learning_rate : float  -- how big each weight correction is (e.g. 0.1)
            seed          : int    -- makes the random start repeatable

        Result (stored on self):
            self.weights  : np.array, shape (n_inputs,)  e.g. [+0.14, -0.23]
            self.bias     : float                        starts at 0.0

        Example:
            p = Perceptron(n_inputs=2)
            p.weights -> array([ 0.14, -0.23])   (random, but same every run)
            p.bias    -> 0.0
        """
        rng = np.random.default_rng(seed)
        # Start with small random weights so we can watch them change.
        self.weights = rng.uniform(-0.5, 0.5, size=n_inputs)
        self.bias = 0.0
        self.learning_rate = learning_rate

    def weighted_sum(self, x):
        """w . x + b  -- the 'net input' before the activation.

        Input:
            x : np.array, shape (n_inputs,)  -- one sample, e.g. [1, 1]
        Output:
            float                            -- a raw score, any real number

        Example (weights = [0.14, 0.07], bias = -0.20, i.e. a trained AND gate):
            weighted_sum([1, 1]) = 0.14*1 + 0.07*1 - 0.20 =  0.01
            weighted_sum([0, 1]) = 0.14*0 + 0.07*1 - 0.20 = -0.13
        """
        return np.dot(self.weights, x) + self.bias

    def predict(self, x):
        """Weighted sum, then step -> final 0/1 answer.

        Input:
            x : np.array, shape (n_inputs,)  -- one sample, e.g. [1, 1]
        Output:
            int                              -- 0 or 1

        Example (same trained AND gate as above):
            predict([1, 1]) -> step( 0.01) -> 1
            predict([0, 1]) -> step(-0.13) -> 0
        """
        return step(self.weighted_sum(x))

    def train(self, X, y, epochs=10, verbose=True):
        """Go through the data `epochs` times, fixing mistakes one sample at a time.

        Input:
            X       : np.array, shape (n_samples, n_inputs)
                      e.g. [[0,0], [0,1], [1,0], [1,1]]
            y       : np.array, shape (n_samples,)  -- the correct answers
                      e.g. [0, 0, 0, 1]  (AND)
            epochs  : int   -- max passes over the data
            verbose : bool  -- print weights after each epoch

        Output:
            list[int] -- mistakes made in each epoch, e.g. [3, 2, 2, 2, 1, 0]
            (side effect: self.weights and self.bias are updated in place)

        One update, worked out (lr = 0.1):
            x = [1, 1], target = 1, prediction = 0
            error = 1 - 0 = +1
            weights += 0.1 * (+1) * [1, 1]   -> each weight grows by 0.1
            bias    += 0.1 * (+1)            -> bias grows by 0.1
        """
        mistakes_per_epoch = []
        for epoch in range(1, epochs + 1):
            mistakes = 0
            for x, target in zip(X, y):
                prediction = self.predict(x)
                error = target - prediction
                if error != 0:
                    mistakes += 1
                    self.weights += self.learning_rate * error * x
                    self.bias += self.learning_rate * error
            mistakes_per_epoch.append(mistakes)

            if verbose:
                w = ", ".join(f"{v:+.2f}" for v in self.weights)
                print(f"  epoch {epoch:2d} | mistakes: {mistakes} | weights: [{w}] bias: {self.bias:+.2f}")

            if mistakes == 0:
                if verbose:
                    print(f"  -> converged after {epoch} epoch(s)")
                break
        return mistakes_per_epoch


# --- Demo -------------------------------------------------------------------

# All four combinations of two binary inputs.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

GATES = {
    "AND": np.array([0, 0, 0, 1]),
    "OR":  np.array([0, 1, 1, 1]),
    "XOR": np.array([0, 1, 1, 0]),  # not linearly separable -> perceptron fails
}


def show_truth_table(p, X, y):
    """Print each input, the expected answer, and what the perceptron says.

    Input:
        p : Perceptron        -- a (trained) perceptron
        X : np.array (4, 2)   -- the four input pairs
        y : np.array (4,)     -- the correct answers
    Output:
        None (prints a table like):
          x1 x2 | target  predicted
           0  0 |   0        0    ok
           ...
          accuracy: 4/4
    """
    correct = 0
    print("  x1 x2 | target  predicted")
    for x, target in zip(X, y):
        pred = p.predict(x)
        correct += pred == target
        mark = "ok" if pred == target else "WRONG"
        print(f"   {x[0]}  {x[1]} |   {target}        {pred}    {mark}")
    print(f"  accuracy: {correct}/{len(y)}")


if __name__ == "__main__":
    for name, y in GATES.items():
        print(f"\n=== Training perceptron on {name} ===")
        p = Perceptron(n_inputs=2, learning_rate=0.1)
        p.train(X, y, epochs=20)
        show_truth_table(p, X, y)

    print(
        "\nWhy XOR fails: a single perceptron draws ONE straight line to split\n"
        "the 1s from the 0s. For XOR, the 1s are at (0,1) and (1,0), on opposite\n"
        "corners -- no single line can separate them. We need more than one\n"
        "perceptron (a hidden layer). That's Step 2."
    )
