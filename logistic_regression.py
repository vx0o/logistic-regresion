"""Educational, single-feature binary logistic regression using only Python."""
import math


def sigmoid(z):
    """Numerically stable sigmoid."""
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1 + exp_z)


def predict_probability(value, weight, bias):
    return sigmoid(weight * value + bias)


def predict(value, weight, bias, threshold=0.5):
    return int(predict_probability(value, weight, bias) >= threshold)


def binary_cross_entropy(features, labels, weight, bias):
    """Mean log loss, computed from logits for numerical stability."""
    total = 0.0
    for value, label in zip(features, labels):
        z = weight * value + bias
        # Equivalent to -y*log(p) - (1-y)*log(1-p).
        total += max(z, 0.0) - label * z + math.log1p(math.exp(-abs(z)))
    return total / len(features)


def fit(features, labels, learning_rate=0.1, epochs=1000):
    """Fit a single weight and bias with batch gradient descent.

    Return (weight, bias, losses), where losses contains the initial loss
    and one loss per completed epoch.
    """
    if not features or len(features) != len(labels):
        raise ValueError("Features and labels must have the same non-zero length.")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Labels must be binary (0 or 1).")
    if learning_rate <= 0 or epochs < 1:
        raise ValueError("Learning rate and epoch count must be positive.")

    weight = bias = 0.0
    losses = [binary_cross_entropy(features, labels, weight, bias)]
    n = len(features)
    for _ in range(epochs):
        dw = db = 0.0
        for value, label in zip(features, labels):
            error = predict_probability(value, weight, bias) - label
            dw += error * value
            db += error

        weight -= learning_rate * dw / n
        bias -= learning_rate * db / n
        losses.append(binary_cross_entropy(features, labels, weight, bias))
    return weight, bias, losses


def main():
    # Illustrative fictional study-hour observations, not real student data.
    features = [1, 2, 3, 4, 5, 6]
    labels = [0, 0, 0, 1, 1, 1]
    weight, bias, losses = fit(features, labels)
    print(f"Trained weight: {weight:.4f}, bias: {bias:.4f}")
    print(f"Training loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print("Training examples (not an independent evaluation):")
    for value, label in zip(features, labels):
        prob = predict_probability(value, weight, bias)
        prediction = predict(value, weight, bias)
        print(f"Hours: {value}, label: {label}, probability: {prob:.4f}, predicted: {prediction}")


if __name__ == "__main__":
    main()
