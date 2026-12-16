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

# The closed-form blueprint sigmoid is the DEFAULT engine so that the classroom demo,
# the written report, and the viva all quote exactly the same numbers on any machine
# (no scikit-learn install required). Set this to True to run the trained
# LogisticRegression model instead, or call compare_with_sklearn() to cross-check both.
USE_TRAINED_SKLEARN = False


class FloodPredictor:
    """Predicts road flood probability and water depth from rainfall and road features."""

    def __init__(self, history_csv_path=None, prefer_sklearn=USE_TRAINED_SKLEARN):
        self.model = None
        self.using_sklearn = False

        self.history_csv_path = history_csv_path

        if prefer_sklearn and SKLEARN_AVAILABLE and history_csv_path:
            self._train_sklearn(history_csv_path)

    def engine_name(self):
        if self.using_sklearn:
            return "scikit-learn LogisticRegression (trained on monsoon_history.csv)"
        return "Pure-Python Logistic Sigmoid (blueprint coefficients)"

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


def compare_with_sklearn(graph, rainfall_mm, closed_form_predictor):
    """Cross-checks the closed-form sigmoid against a freshly trained sklearn model.

    Returns (rows, agreement_percent, trained_ok). Each row is
    (road_name, p_closed, p_sklearn, depth_closed, depth_sklearn, same_decision).
    Used by the AI-validation menu option to show that the lightweight blueprint
    model reproduces the trained model's blocked/open decisions on real road data.
    """
    trained = FloodPredictor(closed_form_predictor.history_csv_path, prefer_sklearn=True)
    if not trained.using_sklearn:
        return [], 0.0, False

    rows = []
    agree = 0
    for fwd, _ in graph.unique_edges:
        p_c, d_c, blocked_c = closed_form_predictor.predict_road_flood(
            rainfall_mm, fwd.avg_elevation_m, fwd.drain_score, fwd.is_underpass
        )
        p_s, d_s, blocked_s = trained.predict_road_flood(
            rainfall_mm, fwd.avg_elevation_m, fwd.drain_score, fwd.is_underpass
        )
        same = blocked_c == blocked_s
        agree += 1 if same else 0
        rows.append((fwd.road_name, p_c, p_s, d_c, d_s, same))

    percent = (agree / len(rows) * 100.0) if rows else 0.0
    return rows, percent, True
