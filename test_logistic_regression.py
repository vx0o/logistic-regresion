import math
import unittest

from logistic_regression import binary_cross_entropy, fit, predict, predict_probability, sigmoid


class LogisticRegressionTests(unittest.TestCase):
    def test_sigmoid(self):
        self.assertAlmostEqual(sigmoid(0), 0.5)
        self.assertAlmostEqual(sigmoid(2) + sigmoid(-2), 1.0)
        self.assertEqual(sigmoid(1000), 1.0)
        self.assertEqual(sigmoid(-1000), 0.0)

    def test_prediction_threshold(self):
        self.assertEqual(predict(-1, 1, 0), 0)
        self.assertEqual(predict(0, 1, 0), 1)
        self.assertEqual(predict(0, 1, 0, threshold=0.6), 0)
        self.assertGreater(predict_probability(2, 1, 0), predict_probability(1, 1, 0))

    def test_training_reduces_loss(self):
        x = [1, 2, 3, 4, 5, 6]
        y = [0, 0, 0, 1, 1, 1]
        w, b, losses = fit(x, y)
        self.assertEqual(len(losses), 1001)
        self.assertAlmostEqual(losses[0], math.log(2))
        self.assertLess(losses[-1], losses[0])
        self.assertAlmostEqual(losses[-1], binary_cross_entropy(x, y, w, b))
        # Functional sanity check on synthetic points not in the fitting set.
        # This is not evidence of real-world generalisation.
        self.assertEqual(predict(1.5, w, b), 0)
        self.assertEqual(predict(5.5, w, b), 1)

    def test_invalid_training_input(self):
        for x, y in [([], []), ([1], []), ([1], [2])]:
            with self.subTest(x=x, y=y):
                with self.assertRaises(ValueError):
                    fit(x, y)


if __name__ == "__main__":
    unittest.main()
