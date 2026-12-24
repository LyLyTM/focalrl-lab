"""Benchmark tables for focalrl-lab (exact Fractions, printed rounded)."""
from fractions import Fraction as F

from focalrl.core import (
    Chain, credit_stats, degenerate_group_prob,
    estimator_variance_per_budget, local_success_prob, locator_census,
    optimal_budget_split, top_share, value_change_mass,
)


def pct(x):
    return f"{float(x) * 100:6.2f}%"


def num(x):
    return f"{float(x):.5f}"


A = Chain([F(4, 5)] * 12)                                   # uniform
B = Chain([F(1, 2) if t in (5, 10, 15) else None
           for t in range(20)])                             # bottlenecks
C = Chain([F(1, 2) if t in (5, 10, 15) else F(19, 20)
           for t in range(20)])                             # + mild steps
D = Chain([F(1, 2) if t in (9, 19, 29, 39) else None
           for t in range(40)])                             # long horizon

print("== 1. Variance decomposition of GRPO advantage A = hist + Astar + suffix")
for name, c, ts in [("A uniform 4/5", A, [0, 5, 11]),
                    ("B 3 bottlenecks", B, [5, 10, 15]),
                    ("C bottlenecks+mild", C, [0, 5, 19])]:
    print(f"{name}: P={pct(c.P)}")
    for t in ts:
        s = credit_stats(c, t)
        print(f"  t={t:2d} VarA={num(s['A_var'])} hist={pct(s['hist_var']/s['A_var'])}"
              f" Astar={pct(s['Astar_var']/s['A_var'])}"
              f" suffix={pct(s['suffix_var']/s['A_var'])}"
              f" good-punished={pct(s['p_good_punished'])}")

print("\n== 2. Neutral steps get pure-noise credit")
s = credit_stats(B, 7)
print(f"B t=7 (neutral): VarA={num(s['A_var'])} Astar_var={num(s['Astar_var'])}"
      f" mismatch share={pct(s['mismatch_var']/s['A_var'])}")

print("\n== 3. Value-change concentration (mass = 2P(1-pi_t), position-free)")
for name, c in [("A", A), ("B", B), ("C", C), ("D", D)]:
    m = value_change_mass(c)
    print(f"{name}: top-1 {pct(top_share(m, 1))}  top-3 {pct(top_share(m, 3))}")

print("\n== 4. Degenerate groups (all outcomes equal -> zero advantage)")
for k in (1, 2, 3, 4, 6, 8):
    c = Chain([F(1, 2) if t % 10 == 9 else None for t in range(10 * k)])
    print(f"k={k} bottlenecks T={c.T:2d} P={pct(c.P)}"
          f" G=16 {pct(degenerate_group_prob(c.P, 16))}"
          f" G=64 {pct(degenerate_group_prob(c.P, 64))}")

print("\n== 5. Same rollout-step budget: global GRPO vs local repair (window=3)")
for name, c, t in [("B", B, 5), ("C", C, 5), ("D", D, 9)]:
    for budget in (200, 400, 2000):
        ng, vg = estimator_variance_per_budget(c, t, budget)
        nl, vl = estimator_variance_per_budget(c, t, budget, window=3)
        print(f"{name} budget={budget:4d} global n={ng:3d} var={num(vg)}"
              f" local n={nl:3d} var={num(vl)} ratio={float(vg/vl):.2f}x")
    g, v = optimal_budget_split(c, t, 400, 3)
    print(f"{name} optimal split of 400: {g} global steps, var={num(v)}")

print("\n== 6. Locator precision x rubric noise (B, budget 400, window 3)")
_, vg = estimator_variance_per_budget(B, 5, 400)
print(f"global var={num(vg)}")
for prec in (F(1), F(4, 5), F(1, 2), F(1, 5)):
    row = []
    for noise in (F(0), F(1, 10), F(1, 4), F(2, 5)):
        _, vl = estimator_variance_per_budget(
            B, 5, 400, window=3, locator_precision=prec, rubric_noise=noise)
        row.append(num(vl))
    print(f"precision={str(prec):4s} noise 0/1/10/1/4/2/5 -> {' '.join(row)}")

print("\n== 7. Local window width (C, bottleneck t=5, budget 600)")
for w in (1, 2, 3, 5, 6, 10, 15):
    n, v = estimator_variance_per_budget(C, 5, 600, window=w)
    print(f"window={w:2d} p_local={pct(local_success_prob(C, 5, w))}"
          f" n={n:3d} var={num(v)}")

print("\n== 8. Locator strategies on failed trajectories")
for name, c in [("A", A), ("B", B), ("C", C), ("D", D)]:
    lc = locator_census(c)
    print(f"{name}: uniform={pct(lc['uniform_precision'])}"
          f" last-step={pct(lc['last_step_precision'])}"
          f" value-change={pct(lc['value_change_precision'])}"
          f" (best t={lc['best_step']})")
