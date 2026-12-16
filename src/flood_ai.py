import csv
import math

try:
    from sklearn.linear_model import LogisticRegression
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Exact blueprint Logistic Regression coefficients (Section 4)
BLUEPRINT_INTERCEPT = -5.2
BLUEPRINT_WEIGHTS = (0.055, 0.42, 0.48, 1.85)
MAX_WATER_DEPTH_CM = 65.0
BLOCKAGE_THRESHOLD_CM = 35.0


class FloodPredictor:
    """Predicts road flood probability and water depth from rainfall and road features."""

    def __init__(self, history_csv_path=None, prefer_sklearn=True):
        self.model = None
        self.using_sklearn = False

        if prefer_sklearn and SKLEARN_AVAILABLE and history_csv_path:
            self._train_sklearn(history_csv_path)

    def _train_sklearn(self, history_csv_path):
        features = []
        labels = []
        with open(history_csv_path, mode="r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                features.append(
                    [
                        float(row["rainfall_mm"]),
                        float(row["elevation_drop"]),
                        float(row["drain_resistance"]),
                        float(row["is_underpass"]),
                    ]
                )
                labels.append(int(row["flooded"]))

        if features and len(set(labels)) == 2:
            # Weak L2 regularization keeps small-sample MLE close to blueprint weights
            clf = LogisticRegression(C=5.0, max_iter=1000)
            clf.fit(features, labels)
            self.model = clf
            self.using_sklearn = True

    def _extract_features(self, rainfall_mm, avg_elevation_m, drain_score, is_underpass):
        x1 = float(rainfall_mm)
        x2 = 125.0 - float(avg_elevation_m)
        x3 = 6.0 - float(drain_score)
        x4 = float(is_underpass)
        return [x1, x2, x3, x4]

    def _pure_python_sigmoid(self, features):
        x1, x2, x3, x4 = features
        w1, w2, w3, w4 = BLUEPRINT_WEIGHTS
        z = BLUEPRINT_INTERCEPT + w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4
        # Clamp z to prevent math.exp overflow under extreme rainfall inputs
        z = max(-60.0, min(60.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def predict_road_flood(self, rainfall_mm, avg_elevation_m, drain_score, is_underpass):
        features = self._extract_features(rainfall_mm, avg_elevation_m, drain_score, is_underpass)

        if self.using_sklearn and self.model is not None:
            prob = float(self.model.predict_proba([features])[0][1])
        else:
            prob = self._pure_python_sigmoid(features)

        depth_cm = prob * MAX_WATER_DEPTH_CM
        is_blocked = depth_cm >= BLOCKAGE_THRESHOLD_CM
        return prob, depth_cm, is_blocked


def update_graph_for_rainfall(graph, rainfall_mm, predictor):
    """Updates every road edge weight and blockage status for a given rainfall (mm)."""
    blocked_edges = []

    for fwd, rev in graph.unique_edges:
        prob, depth_cm, is_blocked = predictor.predict_road_flood(
            rainfall_mm,
            fwd.avg_elevation_m,
            fwd.drain_score,
            fwd.is_underpass,
        )

        # Keep edge weights strictly positive (multiplier >= 1.0) so Dijkstra stays optimal
        if is_blocked:
            weight = float("inf")
            blocked_edges.append(fwd)
        else:
            weight = fwd.base_time_min * (1.0 + 1.5 * prob)

        for edge in (fwd, rev):
            edge.flood_prob = prob
            edge.water_depth_cm = depth_cm
            edge.is_blocked = is_blocked
            edge.current_weight = weight

    return blocked_edges
