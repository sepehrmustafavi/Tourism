import copy
import unittest
from dataclasses import replace

from tourism.data import Catalog, make_synthetic_catalog
from tourism.experiment import Config, run_episode


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.raw = make_synthetic_catalog(60)
        self.catalog = Catalog(self.raw)
        self.config = Config(particles=16, actions=8, budget=3, judgment_budget=6, k=3)

    def test_random_controls_preserve_exposure_and_budget(self):
        same = run_episode(self.catalog, self.config, "random_matched")
        different = run_episode(self.catalog, self.config, "random_unmatched")
        self.assertEqual(same["rows"][-1]["judgments_requested"], 6)
        self.assertEqual(different["rows"][-1]["judgments_requested"], 6)
        pairs = lambda episode, target: [tuple(q["target_pairs"][target]) for q in episode["queries"]]
        self.assertEqual(pairs(same, "V"), pairs(different, "V"))
        self.assertCountEqual(pairs(same, "T"), pairs(different, "T"))
        self.assertTrue(all(q["target_pairs"]["V"] != q["target_pairs"]["T"] for q in different["queries"]))

    def test_feature_change_leaves_reference_and_evidence_fixed(self):
        altered = copy.deepcopy(self.raw)
        for item in altered["items"]:
            item["features"] = {}
        a = run_episode(self.catalog, self.config, "random_matched", reference_catalog=self.catalog)
        b = run_episode(Catalog(altered), self.config, "random_matched", reference_catalog=self.catalog)
        self.assertNotEqual(a["rows"][0]["catalog_hash"], b["rows"][0]["catalog_hash"])
        self.assertEqual(a["rows"][0]["reference_hash"], b["rows"][0]["reference_hash"])
        self.assertEqual(a["actions_ids"], b["actions_ids"])
        self.assertEqual(a["action_reference_utility"], b["action_reference_utility"])
        self.assertEqual(a["history"], b["history"])

    def test_timing_is_not_part_of_catalog_identity(self):
        raw = copy.deepcopy(self.raw)
        raw["items"][0]["extraction"] = {"seconds": 14.0}
        self.assertEqual(Catalog(raw).hash, self.catalog.hash)

    def test_diversity_only_weights_have_defined_ablation(self):
        r = run_episode(self.catalog, replace(self.config, weights=(0., 0., 1.)), "no_diversity")
        self.assertEqual(r["rows"][0]["weights"], [0., 0., 1.])
        self.assertEqual(r["rows"][0]["trace"]["diversity_contribution"], 0.)
