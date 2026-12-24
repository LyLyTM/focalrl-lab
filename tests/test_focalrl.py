import unittest
from fractions import Fraction as F

from focalrl.core import (
    Chain, alive_prob, credit_stats, degenerate_group_prob,
    enumerate_trajectories, estimator_variance_per_budget,
    local_success_prob, locator_census, optimal_budget_split,
    top_share, value_change_mass,
)


def brute_stats(chain, t):
    rows = []
    for prob, actions, alive_before, R in enumerate_trajectories(chain):
        good, alive = actions[t], alive_before[t]
        A = F(R) - chain.P
        Astar = chain.ideal_credit(t, good, alive)
        v = chain.value_alive(t) if alive else F(0)
        rows.append((prob, A, Astar, v - chain.P,
                     F(R) - chain.q_value(t, good, alive)))
    out = {}
    for i, name in enumerate(["A", "Astar", "hist", "suffix"], start=1):
        mean = sum(p * r[i] for p, r in [(r[0], r) for r in rows])
        out[name + "_var"] = sum(r[0] * (r[i] - mean) ** 2 for r in rows)
        out[name + "_mean"] = mean
    return out


class TestChain(unittest.TestCase):
    def test_success_prob(self):
        c = Chain([F(1, 2), None, F(4, 5)])
        self.assertEqual(c.P, F(2, 5))

    def test_invalid_pi(self):
        with self.assertRaises(ValueError):
            Chain([F(1)])
        with self.assertRaises(ValueError):
            Chain([F(0)])

    def test_enumeration_mass(self):
        c = Chain([F(1, 3), None, F(4, 5), F(1, 2)])
        total = sum(p for p, *_ in enumerate_trajectories(c))
        self.assertEqual(total, F(1))
        succ = sum(p for p, a, al, R in enumerate_trajectories(c) if R)
        self.assertEqual(succ, c.P)


class TestCreditStats(unittest.TestCase):
    def setUp(self):
        self.chains = [
            Chain([F(4, 5)] * 6),
            Chain([F(1, 2) if t in (1, 3) else None for t in range(5)]),
            Chain([F(1, 2), F(19, 20), None, F(3, 4), F(9, 10)]),
        ]

    def test_closed_form_matches_brute_force(self):
        for c in self.chains:
            for t in range(c.T):
                s, b = credit_stats(c, t), brute_stats(c, t)
                for k in b:
                    self.assertEqual(s[k], b[k], (c.pis, t, k))

    def test_variance_decomposition(self):
        for c in self.chains:
            for t in range(c.T):
                s = credit_stats(c, t)
                self.assertEqual(
                    s["hist_var"] + s["Astar_var"] + s["suffix_var"],
                    s["A_var"])
                self.assertEqual(s["mismatch_var"],
                                 s["hist_var"] + s["suffix_var"])

    def test_signal_unbiased(self):
        for c in self.chains:
            for t in c.critical:
                s = credit_stats(c, t)
                self.assertEqual(s["signal_grpo"], s["signal_ideal"])

    def test_bad_never_rewarded(self):
        for c in self.chains:
            for t in c.critical:
                self.assertEqual(credit_stats(c, t)["p_bad_rewarded"], F(0))

    def test_last_critical_good_never_punished(self):
        for c in self.chains:
            t = c.critical[-1]
            self.assertEqual(credit_stats(c, t)["p_good_punished"], F(0))

    def test_first_step_no_history_offset(self):
        for c in self.chains:
            self.assertEqual(credit_stats(c, 0)["hist_var"], F(0))

    def test_neutral_step_zero_ideal_credit(self):
        c = Chain([F(1, 2), None, F(1, 2)])
        s = credit_stats(c, 1)
        self.assertEqual(s["Astar_var"], F(0))
        self.assertEqual(s["mismatch_var"], s["A_var"])


class TestConcentration(unittest.TestCase):
    def test_mass_closed_form_vs_brute(self):
        c = Chain([F(1, 2), F(19, 20), None, F(3, 4)])
        mass = value_change_mass(c)
        for t in range(c.T):
            brute = F(0)
            for prob, actions, alive_before, R in enumerate_trajectories(c):
                v = c.value_alive(t) if alive_before[t] else F(0)
                alive_next = alive_before[t] and (
                    c.pis[t] is None or actions[t])
                v_next = (c.value_alive(t + 1)
                          if alive_next and t + 1 < c.T
                          else F(1) if alive_next else F(0))
                brute += prob * abs(v_next - v)
            self.assertEqual(mass[t], brute)

    def test_equal_pi_equal_mass(self):
        c = Chain([F(4, 5)] * 12)
        self.assertEqual(top_share(value_change_mass(c), 3), F(1, 4))

    def test_bottleneck_concentration(self):
        c = Chain([F(1, 2) if t in (5, 10, 15) else F(19, 20)
                   for t in range(20)])
        self.assertGreater(top_share(value_change_mass(c), 3), F(3, 5))


class TestDegenerate(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(degenerate_group_prob(F(1, 2), 4), F(1, 8))

    def test_long_horizon_degenerates(self):
        c = Chain([F(1, 2) if t % 10 == 9 else None for t in range(80)])
        self.assertGreater(degenerate_group_prob(c.P, 16), F(9, 10))


class TestLocalRepair(unittest.TestCase):
    def setUp(self):
        self.c = Chain([F(1, 2) if t in (5, 10, 15) else None
                        for t in range(20)])

    def test_local_success(self):
        self.assertEqual(local_success_prob(self.c, 5, 3), F(1, 2))
        self.assertEqual(local_success_prob(self.c, 5, 6), F(1, 4))

    def test_local_beats_global_same_budget(self):
        _, vg = estimator_variance_per_budget(self.c, 5, 400)
        _, vl = estimator_variance_per_budget(self.c, 5, 400, window=3)
        self.assertLess(vl, vg)

    def test_precision_and_noise_inflate_variance(self):
        _, base = estimator_variance_per_budget(self.c, 5, 400, window=3)
        _, low_prec = estimator_variance_per_budget(
            self.c, 5, 400, window=3, locator_precision=F(1, 2))
        _, noisy = estimator_variance_per_budget(
            self.c, 5, 400, window=3, rubric_noise=F(1, 4))
        self.assertEqual(low_prec, 4 * base)
        self.assertGreater(noisy, base)

    def test_useless_rubric(self):
        n, var = estimator_variance_per_budget(
            self.c, 5, 400, window=3, rubric_noise=F(1, 2))
        self.assertEqual((n, var), (0, None))

    def test_optimal_split_all_local_when_local_dominates(self):
        g, _ = optimal_budget_split(self.c, 5, 400, 3)
        self.assertEqual(g, 0)

    def test_budget_too_small(self):
        self.assertEqual(
            estimator_variance_per_budget(self.c, 5, 10), (0, None))


class TestLocator(unittest.TestCase):
    def test_first_fail_dist_sums_to_one(self):
        c = Chain([F(1, 2), F(19, 20), None, F(3, 4)])
        lc = locator_census(c)
        self.assertEqual(sum(lc["first_fail_dist"]), F(1))

    def test_value_change_locator_beats_uniform(self):
        c = Chain([F(1, 2) if t in (5, 10, 15) else None
                   for t in range(20)])
        lc = locator_census(c)
        self.assertGreater(lc["value_change_precision"],
                           10 * lc["uniform_precision"])
        self.assertEqual(lc["best_step"], 5)

    def test_alive_prob(self):
        c = Chain([F(1, 2), None, F(1, 4)])
        self.assertEqual(alive_prob(c, 2), F(1, 2))


if __name__ == "__main__":
    unittest.main()
