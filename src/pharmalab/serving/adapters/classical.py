import json

import numpy as np

from ...ml.artifacts import load_model


class BoostedTrees:
    def __init__(self, path):
        learner = json.loads(path.read_bytes())["learner"]
        booster = learner["gradient_booster"]
        params = learner["learner_model_param"]
        if (
            booster["name"] != "gbtree"
            or learner["objective"]["name"] != "reg:squarederror"
            or int(params["num_target"]) != 1
        ):
            raise ValueError("Неподдерживаемая конфигурация XGBoost")
        trees = booster["model"]["trees"]
        self.base = np.float32(params["base_score"].strip("[]"))
        self.width = int(params["num_feature"])
        self.roots = np.cumsum(
            [0] + [len(t["left_children"]) for t in trees[:-1]], dtype=np.int32
        )

        def child_offsets(key):
            offsets = []
            for tree, root in zip(trees, self.roots, strict=True):
                children = np.asarray(tree[key], dtype=np.int32)
                offsets.append(np.where(children < 0, -1, children + root))
            return np.concatenate(offsets)

        self.left = child_offsets("left_children")
        self.right = child_offsets("right_children")
        self.column = np.concatenate([t["split_indices"] for t in trees])
        self.condition = np.concatenate([t["split_conditions"] for t in trees]).astype(
            np.float32
        )
        if any(any(t["split_type"]) for t in trees):
            raise ValueError("Категориальные сплиты требуют отдельного адаптера")

    def predict(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("Неверная ширина или неконечные признаки XGBoost")
        nodes = np.broadcast_to(self.roots, (len(x), len(self.roots))).copy()
        rows = np.arange(len(x))[:, None]
        while True:
            left = self.left[nodes]
            branches = left >= 0
            if not branches.any():
                break
            before = x[rows, self.column[nodes]] < self.condition[nodes]
            nodes = np.where(branches, np.where(before, left, self.right[nodes]), nodes)
        leaves = self.condition[nodes]
        base = np.full((len(x), 1), self.base, dtype=np.float32)
        return np.cumsum(np.column_stack((base, leaves)), axis=1, dtype=np.float32)[
            :, -1
        ]


class ClassicalPredictor:
    def __init__(self, folder, feature_set):
        tree = folder / "booster.json"
        self.model = BoostedTrees(tree) if tree.exists() else load_model(folder)
        self.feature_set = feature_set

    def predict(self, molecules):
        return self.model.predict(
            np.stack([m.features(self.feature_set) for m in molecules])
        )
