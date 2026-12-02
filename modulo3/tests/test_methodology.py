import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_processing import per_user_split, verify_partition
from src.evaluation import catalog_metrics
from src.neural_models import build_negative_examples, ContentNCFModel
from src.config import load_project_config


class MethodologyTests(unittest.TestCase):
    def test_final_config_is_loadable_and_central(self):
        project = Path(__file__).resolve().parents[1]
        config = load_project_config(project)
        self.assertEqual(config["neural"]["embedding_dim"], 8)
        self.assertEqual(config["neural"]["hidden_dim"], 16)
        self.assertEqual(config["seed_experiment"]["count"], 30)
        self.assertIn(10, config["k_values"])

    def test_split_handles_single_two_and_many_interactions(self):
        interactions = pd.DataFrame(
            [
                {"UserID": 1, "DestinationID": 101, "rating": 5.0},
                {"UserID": 2, "DestinationID": 201, "rating": 5.0},
                {"UserID": 2, "DestinationID": 202, "rating": 3.0},
                *[
                    {"UserID": 3, "DestinationID": 300 + i, "rating": float(i % 5 + 1)}
                    for i in range(5)
                ],
            ]
        )
        train, val, test = per_user_split(interactions, seed=42)
        verification = verify_partition(train, val, test)

        self.assertFalse(train.empty)
        self.assertEqual(set(train["UserID"]), {1, 2, 3})
        self.assertEqual(verification["train_val_pair_intersection"], 0)
        self.assertEqual(verification["train_test_pair_intersection"], 0)
        self.assertEqual(verification["val_test_pair_intersection"], 0)
        self.assertEqual(verification["users_in_train_empty"], [])

    def test_negative_sampling_excludes_test_positive_pairs(self):
        train = pd.DataFrame([
            {"UserID": 1, "DestinationID": 1, "rating": 5.0},
        ])
        val = pd.DataFrame([
            {"UserID": 1, "DestinationID": 2, "rating": 3.0},
        ])
        test = pd.DataFrame([
            {"UserID": 1, "DestinationID": 3, "rating": 5.0},
        ])
        examples = build_negative_examples(
            train, val, test,
            user_ids=[1],
            destination_ids=[1, 2, 3, 4],
            user_to_idx={1: 0},
            destination_to_idx={1: 0, 2: 1, 3: 2, 4: 3},
            negative_count=4,
            seed=42,
        )
        negative_items = {
            destination_idx
            for _, destination_idx, label in examples
            if label == 0.0
        }
        negative_destination_ids = {
            destination_id
            for destination_id, destination_idx in {
                1: 0, 2: 1, 3: 2, 4: 3
            }.items()
            if destination_idx in negative_items
        }
        self.assertNotIn(1, negative_destination_ids)
        self.assertNotIn(2, negative_destination_ids)
        self.assertNotIn(3, negative_destination_ids)

    def test_catalog_coverage_and_share(self):
        result = catalog_metrics(
            recommendations={1: [1, 2], 2: [1, 3]},
            destination_ids=[1, 2, 3, 4],
            k=2,
        )
        self.assertAlmostEqual(result["catalog_coverage"], 0.75)
        self.assertAlmostEqual(result["top10_destination_share"], 1.0)

    def test_neural_save_and_load_score_equivalence(self):
        train = pd.DataFrame([
            {"UserID": 1, "DestinationID": 1, "rating": 5.0},
            {"UserID": 1, "DestinationID": 2, "rating": 3.0},
        ])
        val = pd.DataFrame([
            {"UserID": 1, "DestinationID": 3, "rating": 5.0},
        ])
        test = pd.DataFrame([
            {"UserID": 1, "DestinationID": 4, "rating": 5.0},
        ])
        user_features = np.array([[1.0, 0.0]], dtype=np.float32)
        item_features = np.eye(4, dtype=np.float32)
        model = ContentNCFModel(embedding_dim=4, hidden_dim=8, epochs=2, negatives=1, seed=42)
        model.fit(
            train, val, test,
            user_ids=[1],
            destination_ids=[1, 2, 3, 4],
            user_to_idx={1: 0},
            destination_to_idx={1: 0, 2: 1, 3: 2, 4: 3},
            user_features=user_features,
            item_features=item_features,
        )
        before = model.score(1, [1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model.save(path)
            loaded = model.load(path)
        after = loaded.score(1, [1, 2, 3, 4])
        np.testing.assert_allclose(before, after, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()


class ConfigurationTests(unittest.TestCase):
    def test_every_parameter_is_documented_and_overridable(self):
        import json
        from src.config import apply_overrides, leaf_keys, load_project_config

        project = Path(__file__).resolve().parents[1]
        raw = json.loads((project / "configs" / "final.json").read_text(encoding="utf-8"))
        documented = {key for key in raw["_documentacion"] if not key.startswith("_")}
        self.assertEqual(documented, set(leaf_keys(raw)))
        config = load_project_config(project)
        self.assertNotIn("_documentacion", config)
        changed = apply_overrides(config, ["neural.embedding_dim=32", "k_values=[3,7]", "neural.activation=tanh"])
        self.assertEqual(changed["neural"]["embedding_dim"], 32)
        self.assertEqual(changed["k_values"], [3, 7])
        self.assertEqual(changed["neural"]["activation"], "tanh")
        self.assertEqual(config["neural"]["embedding_dim"], 8)
        with self.assertRaises(ValueError):
            apply_overrides(config, ["neural.no_existe=1"])
