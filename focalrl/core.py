"""Exact toy model of trajectory-level (GRPO) vs action-level credit.

Inspired by the abstract of arXiv:2612.37570 (FocalRL).  This module does
NOT reproduce the authors' system or numbers; it defines a small chain MDP
where every quantity is an exact ``fractions.Fraction``.

Model
-----
A task is a chain of ``T`` steps.  Each step is either *critical* (the
policy picks the good action with probability ``pi``; a bad action dooms
the task) or *neutral* (the action cannot affect the outcome).  The
outcome reward ``R`` is 1 iff every critical action is good.

GRPO-style credit assigns the same trajectory advantage ``A = R - P``
(``P`` = success probability, the large-group limit of the group mean) to
every action.  The ideal action credit is ``A*_t = Q(s_t, a_t) - V(s_t)``.
The mismatch decomposes exactly as

    A - A*_t = [V(s_t) - P]        (history value offset)
             + [R - Q(s_t, a_t)]   (suffix stochasticity)

Focal-style repair restores the state just before a located error and
samples a short local continuation scored by a rubric; we model its
credit estimator, its degenerate-group rate, locator precision and rubric
noise, all under a fixed rollout-step budget.
"""

from fractions import Fraction
from itertools import product

F = Fraction


def _check_pi(pi):
    if not (F(0) < pi < F(1)):
        raise ValueError("pi must be in (0, 1)")


class Chain:
    """Chain of steps; ``pis[t]`` is None for neutral steps else pi_t."""

    def __init__(self, pis):
        self.pis = tuple(pis)
        for pi in self.pis:
            if pi is not None:
                _check_pi(pi)
        self.T = len(self.pis)
        self.critical = [t for t, pi in enumerate(self.pis) if pi is not None]
        # suffix_prod[t] = prod of pi_j over critical j >= t
        self.suffix_prod = []
        acc = F(1)
        for t in range(self.T - 1, -1, -1):
            if self.pis[t] is not None:
                acc *= self.pis[t]
            self.suffix_prod.append(acc)
        self.suffix_prod.reverse()
        self.P = acc  # overall success probability

    def value_alive(self, t):
        """V(s_t) when no earlier critical action failed."""
        return self.suffix_prod[t] if t < self.T else F(1)

    def q_value(self, t, good, alive=True):
        if not alive:
            return F(0)
        if self.pis[t] is None:
            return self.suffix_prod[t]
        if not good:
            return F(0)
        return self.suffix_prod[t] / self.pis[t]

    def ideal_credit(self, t, good, alive=True):
        v = self.value_alive(t) if alive else F(0)
        return self.q_value(t, good, alive) - v


def enumerate_trajectories(chain):
    """Yield (prob, actions, alive_before, R); actions[t] True = good."""
    crit = chain.critical
    for bits in product([True, False], repeat=len(crit)):
        prob = F(1)
        actions = [True] * chain.T
        for t, good in zip(crit, bits):
            actions[t] = good
            prob *= chain.pis[t] if good else (1 - chain.pis[t])
        alive_before = []
        alive = True
        for t in range(chain.T):
            alive_before.append(alive)
            if chain.pis[t] is not None and not actions[t]:
                alive = False
        yield prob, tuple(actions), tuple(alive_before), (1 if alive else 0)


def _mean_var(pairs):
    mean = sum(p * x for p, x in pairs)
    var = sum(p * (x - mean) ** 2 for p, x in pairs)
    return mean, var


def alive_prob(chain, t):
    """P(no critical action before t failed)."""
    a = F(1)
    for j in range(t):
        if chain.pis[j] is not None:
            a *= chain.pis[j]
    return a


def credit_stats(chain, t):
    """Exact moments of GRPO advantage vs ideal credit at step t.

    Closed forms (cross-checked against brute-force enumeration in tests):
    A = hist + Astar + suffix with the three parts pairwise uncorrelated,
    so Var(A) = Var(hist) + Var(Astar) + Var(suffix).  The GRPO signal
    E[A|good] - E[A|bad] equals the ideal signal exactly: trajectory
    credit is unbiased for the action contrast, only noisier.
    """
    P = chain.P
    a = alive_prob(chain, t)
    suffix = chain.suffix_prod[t]
    hist_var = a * suffix ** 2 - P ** 2
    pi = chain.pis[t]
    if pi is None:
        astar_var = F(0)
        q_alive = suffix
        suffix_var = a * q_alive * (1 - q_alive)
    else:
        astar_var = a * suffix ** 2 * (1 - pi) / pi
        q_good = suffix / pi
        suffix_var = a * pi * q_good * (1 - q_good)
    out = {
        "A_mean": F(0), "A_var": P * (1 - P),
        "Astar_mean": F(0), "Astar_var": astar_var,
        "hist_mean": F(0), "hist_var": hist_var,
        "suffix_mean": F(0), "suffix_var": suffix_var,
        "mismatch_var": hist_var + suffix_var,
    }
    if pi is not None:
        out["p_good_punished"] = 1 - suffix / pi
        out["p_bad_rewarded"] = F(0)
        out["signal_grpo"] = suffix / pi
        out["signal_ideal"] = suffix / pi
    return out


def degenerate_group_prob(P, G):
    """P(all G sampled trajectories share the same outcome) -> zero advantage."""
    return P ** G + (1 - P) ** G


def value_change_mass(chain):
    """Expected |V(s_{t+1}) - V(s_t)| per step.

    Closed form: 2*P*(1-pi_t) at critical steps, 0 at neutral steps --
    position-independent; concentration comes only from pi heterogeneity.
    """
    return [F(0) if pi is None else 2 * chain.P * (1 - pi)
            for pi in chain.pis]


def top_share(mass, k):
    """Share of total value-change mass carried by the k largest steps."""
    total = sum(mass)
    if total == 0:
        return F(0)
    return sum(sorted(mass, reverse=True)[:k]) / total


# --- Focal-style local repair ---------------------------------------------

def local_success_prob(chain, t, window):
    """Success prob of a continuation restored alive just before step t,
    covering steps t .. t+window-1 (rubric = all critical in window good)."""
    p = F(1)
    for j in range(t, min(chain.T, t + window)):
        if chain.pis[j] is not None:
            p *= chain.pis[j]
    return p


def estimator_variance_per_budget(chain, t, budget_steps, window=None,
                                  locator_precision=F(1),
                                  rubric_noise=F(0)):
    """Variance of the mean credit signal for step t under a step budget.

    Global (window=None): each sample is a full trajectory of T steps;
    the per-sample signal is the GRPO advantage A (its variance around
    the ideal-credit mean is what the policy gradient must average out).
    Local: each sample costs ``window`` steps, restored alive before t;
    reward is the rubric outcome of the window, flipped with prob
    ``rubric_noise``; with prob ``1 - locator_precision`` the located
    step is not t at all, so the sample carries no signal about t
    (modelled as an independent coin with the same marginal).
    Returns (n_samples, variance_of_mean) with n_samples floored.
    """
    if window is None:
        cost = chain.T
        var_one = credit_stats(chain, t)["A_var"]
    else:
        cost = window
        p_loc = local_success_prob(chain, t, window)
        # rubric reward marginal after noise
        q = p_loc * (1 - rubric_noise) + (1 - p_loc) * rubric_noise
        # signal-bearing part scales with precision; the rest is noise
        # with the same marginal variance.
        var_one = q * (1 - q)
        # effective signal amplitude shrinks by precision*(1-2*noise);
        # variance of the *rescaled* unbiased estimator:
        amp = locator_precision * (1 - 2 * rubric_noise)
        if amp == 0:
            return 0, None
        var_one = var_one / (amp * amp)
    n = budget_steps // cost
    if n == 0:
        return 0, None
    return n, var_one / n


def optimal_budget_split(chain, t, budget_steps, window,
                         locator_precision=F(1), rubric_noise=F(0)):
    """Best split of budget between global and local samples (inverse-
    variance combination); returns (global_steps, combined_variance)."""
    best = None
    for g_steps in range(0, budget_steps + 1):
        _, var_g = estimator_variance_per_budget(chain, t, g_steps)
        _, var_l = estimator_variance_per_budget(
            chain, t, budget_steps - g_steps, window,
            locator_precision, rubric_noise)
        if var_g is None and var_l is None:
            continue
        if var_g is None:
            combined = var_l
        elif var_l is None:
            combined = var_g
        else:
            combined = 1 / (1 / var_g + 1 / var_l)
        if best is None or combined < best[1]:
            best = (g_steps, combined)
    return best


def locator_census(chain):
    """Among failed trajectories, distribution of the first failing step
    vs locator strategies: uniform random step, last step, and the step
    with largest expected value change."""
    if chain.P == 1:
        return None
    dist = [F(0)] * chain.T
    for t in chain.critical:
        dist[t] = alive_prob(chain, t) * (1 - chain.pis[t]) / (1 - chain.P)
    mass = value_change_mass(chain)
    best_step = max(range(chain.T), key=lambda t: mass[t])
    return {
        "first_fail_dist": dist,
        "uniform_precision": sum(dist) / chain.T,
        "last_step_precision": dist[-1],
        "value_change_precision": dist[best_step],
        "best_step": best_step,
    }
