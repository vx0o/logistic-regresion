# Logistic Regression from Scratch

An educational implementation of single-feature binary logistic regression in Python, using only the standard library. The aim is to understand sigmoid activation, binary cross-entropy (log loss), and batch gradient descent without relying on machine learning libraries.

## Model and training

For an input `x`, the model calculates a logit `z = w * x + b` and a probability `p = 1 / (1 + exp(-z))`. A predicted class is obtained by applying a threshold (0.5 by default).

Training minimises mean binary cross-entropy. Each epoch averages the gradients of the weight and bias over all examples, then updates both parameters in the direction of decreasing loss. The implementation uses numerically stable sigmoid and log-loss formulas.

## Run

Python 3 only; no external packages are required.

```bash
python logistic_regression.py
python -m unittest -v
```

Example output for the default toy dataset:

```text
Trained weight: 1.7036, bias: -5.6903
Training loss: 0.6931 -> 0.1516
```

The script also displays each training input, its true label, predicted probability and predicted class.

## Limitations

The six labelled study-hour observations are fictional examples used to demonstrate the algorithm. The decreasing training loss is evidence that the optimisation works on those examples, not a measurement of real-world performance. Unit tests include functional checks on synthetic inputs, but this is not a validated predictive model.

## Files

- `logistic_regression.py`: reusable model functions and demonstration.
- `test_logistic_regression.py`: unit tests for sigmoid, predictions, training loss and invalid input.
- `notes.md`: mathematical intuition and learning notes.

## Next steps

Try a larger public dataset, separate training and testing data, and compare performance against a standard logistic regression implementation.
