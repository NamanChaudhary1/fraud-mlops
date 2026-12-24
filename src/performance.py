from prometheus_client.core import GaugeMetricFamily

from src.traffic import performance


class PerformanceCollector:
    """Build a fresh snapshot on each scrape so expired labels disappear."""

    def __init__(self, path):
        self.path = path

    def collect(self):
        labeled = GaugeMetricFamily(
            "fraud_labeled_transactions", "Retained predictions with ground truth", labels=["version"]
        )
        positives = GaugeMetricFamily(
            "fraud_confirmed_frauds", "Confirmed frauds among labeled predictions", labels=["version"]
        )
        flags = GaugeMetricFamily(
            "fraud_labeled_flags", "Labeled predictions flagged as fraud", labels=["version"]
        )
        precision = GaugeMetricFamily(
            "fraud_model_precision", "True positives divided by labeled fraud predictions", labels=["version"]
        )
        recall = GaugeMetricFamily(
            "fraud_model_recall", "True positives divided by confirmed frauds", labels=["version"]
        )
        for version, total, predicted, actual, true_positives in performance(self.path):
            labeled.add_metric([version], total)
            positives.add_metric([version], actual)
            flags.add_metric([version], predicted)
            if predicted:
                precision.add_metric([version], true_positives / predicted)
            if actual:
                recall.add_metric([version], true_positives / actual)
        yield labeled
        yield positives
        yield flags
        yield precision
        yield recall
