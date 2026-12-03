"""Tests of monthly cost accounting, fixed contracts, and warm-start selection."""
from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from agent.ppo.train import make_networks
from agent.ppo.train_staged_hybrid import (
    FixedScalePPO, evaluate, full_day_step, neighbours, read_lc_base,
    run_episode, train, validate_settings,
)
from agent.training_utils import init_base_env, set_seed, compact_order_metadata, make_episode_env
from environment.class_public import load_config
from test_review_fixes import synthetic_orders


class StagedHybridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.p = load_config()
        self.p["experiment"].update(device="cpu", visdom=False, total_days=3)
        self.env = init_base_env(self.p)
        policy, value = make_networks(self.env, self.p)
        torch.nn.init.zeros_(policy.action_mean.weight)
        torch.nn.init.zeros_(policy.action_mean.bias)
        self.agent = FixedScalePPO(policy, value, parameters=self.p, device="cpu")

    def test_compaction_preserves_simulation_and_episode_isolation(self):
        original = synthetic_orders(days=2, per_day=3)
        compact = compact_order_metadata(copy.deepcopy(original))
        a, _ = run_episode(self.agent, self.env, original, np.array([3, 1, 1, 1]),
                           self.p, training=False, seed=42)
        b, _ = run_episode(self.agent, self.env, compact, np.array([3, 1, 1, 1]),
                           self.p, training=False, seed=42)
        self.assertEqual(a, b)
        episode, _ = make_episode_env(self.env, compact)
        episode.orders_not_arrived[0].complete_time = 123
        episode.orders_not_arrived[0].parameters['order']['unit_delay_cost'] = 99
        self.assertIsNone(compact[0].complete_time)
        self.assertNotEqual(compact[0].parameters['order']['unit_delay_cost'], 99)
        self.assertIs(compact[0].items, compact[0].unpicked_items)

    def test_lc_reader_checks_identity_and_reads_zone_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lc.csv"
            row = {"decision_index": 0, "mode": "long", "month": 9, "item_count": 10,
                   "n_robots_long": 11, "n_pickers_long_area1": 2,
                   "n_pickers_long_area2": 3, "n_pickers_long_area3": 2}
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerow(row)
            np.testing.assert_array_equal(read_lc_base(path, self.p), [11, 2, 3, 2])
            self.p["experiment"]["month"] = 8
            with self.assertRaises(ValueError):
                read_lc_base(path, self.p)

    def test_month_end_cost_includes_first_day_and_idle_days(self):
        base = np.array([3, 1, 1, 1])
        result, rows = run_episode(self.agent, self.env, [], base, self.p,
                                   training=False, seed=0, record=True)
        expected = 3 * 28800 * (3 * self.p["robot"]["long_term_unit_run_cost"]
                                + 3 * self.p["picker"]["long_term_unit_time_cost"])
        self.assertAlmostEqual(result["total_cost"], expected)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["n_robots_long"], 3)
        self.assertEqual(rows[-1]["n_robots_short"], 0)

    def test_later_releases_cannot_remove_long_term_resources(self):
        env = copy.deepcopy(self.env)
        env.reset([])
        _, r0, _ = full_day_step(env, np.array([3, 1, 1, 1]), first_step=True)
        _, r1, _ = full_day_step(env, np.array([2, 1, 1, 1]))
        _, r2, done = full_day_step(env, np.array([-100, -100, -100, -100]))
        self.assertTrue(done)
        self.assertEqual(len(env.robots), 3)
        self.assertEqual(len(env.pickers), 3)
        self.assertTrue(all(r.rent == "long" for r in env.robots))
        self.assertAlmostEqual(-(r0 + r1 + r2), env.total_cost_current)

    def test_rewards_use_fixed_scale_not_trajectory_centering(self):
        rewards = torch.tensor([-10.0, -20.0, -30.0])
        scaled = self.agent._preprocess_rewards(rewards)
        torch.testing.assert_close(scaled, rewards / 10000.0)
        self.assertNotEqual(float(scaled.sum()), 0.0)

    def test_neighbours_are_local_feasible_and_include_lc(self):
        base = np.array([2, 1, 1, 1])
        candidates = list(neighbours(base))
        self.assertEqual(len(candidates), 6)
        self.assertTrue(all(np.all(c >= 1) for c in candidates))
        self.assertTrue(all(np.abs(c - base).sum() <= 1 for c in candidates))

    def test_evaluation_does_not_update_policy_or_consume_training_rng(self):
        before = copy.deepcopy(self.agent.policy.state_dict())
        set_seed(7)
        expected = torch.rand(4)
        set_seed(7)
        a = evaluate(self.agent, self.env, [], np.array([2, 1, 1, 1]), self.p, [100000])
        torch.testing.assert_close(torch.rand(4), expected)
        b = evaluate(self.agent, self.env, [], np.array([2, 1, 1, 1]), self.p, [100000])
        self.assertEqual(a, b)
        for name, weight in before.items():
            torch.testing.assert_close(weight, self.agent.policy.state_dict()[name])
        self.assertEqual(len(self.agent.buffer), 0)

    def test_two_stage_smoke_and_lc_fallback(self):
        s = self.p["experiment"]["staged_hybrid"]
        s.update(warmup_episodes=2, min_warmup_episodes=2, eval_every=1,
                 patience=1, search_rounds=1, adapt_episodes=1,
                 relative_tolerance=1.0, validation_seeds=[100000], test_seeds=[200000])
        orders = synthetic_orders(days=3, per_day=2)
        with tempfile.TemporaryDirectory() as d:
            self.p["paths"]["staged_hybrid_output_dir"] = d
            summary = json.loads(train(self.p, orders=orders, lc_base=[3, 1, 1, 1]).read_text())
            self.assertEqual(summary["status"], "completed")
            self.assertLessEqual(summary["selected_validation"]["mean_cost"], summary["lc_validation"]["mean_cost"])
            self.assertGreater(summary["training_episodes"], 2)
            self.assertEqual(len(list(Path(d).glob("*.pth"))), 1)
            self.assertEqual(len(list(Path(d).glob("*_best_config.csv"))), 1)

    def test_nonplateau_does_not_unfreeze_base(self):
        s = self.p["experiment"]["staged_hybrid"]
        s.update(warmup_episodes=1, min_warmup_episodes=1, eval_every=1, patience=2,
                 validation_seeds=[100000], test_seeds=[200000])
        with tempfile.TemporaryDirectory() as d:
            self.p["paths"]["staged_hybrid_output_dir"] = d
            summary = json.loads(train(self.p, orders=[], lc_base=[2, 1, 1, 1]).read_text())
            self.assertEqual(summary["status"], "warmup_not_stable")
            self.assertEqual(summary["selected_base"], [2, 1, 1, 1])
            self.assertEqual(summary["training_episodes"], 1)

    def test_validation_and_test_seeds_must_be_separate(self):
        s = self.p["experiment"]["staged_hybrid"]
        s["test_seeds"] = s["validation_seeds"]
        with self.assertRaises(ValueError):
            validate_settings(self.p)


if __name__ == "__main__":
    unittest.main()
