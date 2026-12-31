# Neural Network from Scratch

A step-by-step introduction to neural networks, written for clarity rather than speed. It goes from a single perceptron to a multi-layer network trained with backpropagation. Each step has Python code (NumPy only) and an interactive browser visualization.

**Live demo:** https://tejasing-st.github.io/neural-network-from-scratch/

## Contents

| Step | Code | Visualization | What it shows |
|------|------|---------------|---------------|
| 1 | [`perceptron.py`](perceptron.py) | [`perceptron_viz.html`](perceptron_viz.html) | One perceptron with a step activation, trained with Rosenblatt's rule to learn AND. |
| 2 | [`network.py`](network.py) | [`network_viz.html`](network_viz.html) | `Layer` and `Network` classes with sigmoid activation and backpropagation. Learns AND, AND+OR together, and XOR with 1, 2 and 3 layers. |

## Run the Python

```bash
pip install -r requirements.txt
python perceptron.py
python network.py
```

## Run the visualizations

They are static HTML/JS with no backend and no build step. Open the `.html` files directly in a browser, or use the hosted version above. (Google Fonts are loaded from a CDN. Without a connection the pages fall back to system fonts.)

## Key ideas

- A neuron computes `activation(w · x + b)`.
- A single perceptron can only separate linearly separable data, so it can learn AND but not XOR.
- Swapping the step function for a sigmoid gives a slope everywhere, which lets backpropagation push error backwards through hidden layers. That is what makes XOR learnable.
