import unittest

from eval.eval_cfg import compare_families


class Finder:
    def __init__(self, scores):
        self.scores = scores

    def nearest(self, sequence):
        return None, self.scores[sequence]


class FamilyProxyTests(unittest.TestCase):
    def test_closest_ties_and_unscorable_are_distinct(self):
        finders = {
            "AcyP": Finder({"AAA": 0.9, "CCC": 0.7, "D": float("nan")}),
            "HPr": Finder({"AAA": 0.6, "CCC": 0.7, "D": float("nan")}),
            "HU": Finder({"AAA": 0.4, "CCC": 0.5, "D": float("nan")}),
        }
        scores = compare_families(["AAA", "CCC", "D", "X"], finders)
        self.assertEqual(scores["closest"].tolist(), ["AcyP", "tie", "unscorable", "unscorable"])


if __name__ == "__main__":
    unittest.main()
