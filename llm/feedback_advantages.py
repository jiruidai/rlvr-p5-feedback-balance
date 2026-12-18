"""Feedback weighting of GRPO advantages: the proposal's weighted advantage and the raw estimator.

weighted_grpo (proposal): A_i = 2[alpha*r_i + (1-alpha)*(1-r_i)] * A_hat_i, where A_hat_i is the
    group-normalised advantage (r_i - group mean) / (group std + eps) that TRL has already computed.
    alpha=1 keeps only correct responses, alpha=0 only incorrect ones, alpha=1/2 is plain GRPO.
raw (course document, midterm): A_i = r_i - (1 - lam), with no mean subtraction and no std
    division. The coefficient comes from src.feedback_lab.coefficients, so it is defined once.
format term: both estimators then add beta * Phi_i (format_advantages), the format reward centred over
    the group's finished responses. Phi depends on neither alpha nor lambda, so runs that differ in the
    weight differ only in the weighted part, and the raw estimator keeps one expected update for every lambda.

A reward function cannot express the weighting: TRL standardises the reward sum within each group, so
rewards r, r - 1 and r - (1 - lam) all give the same advantages.

Only elementwise arithmetic is used in apply_feedback, so it accepts numpy arrays or torch tensors.
"""
import numpy as np

from src.feedback_lab import coefficients

ESTIMATORS = ("weighted_grpo", "raw")


def group_advantages(rewards, G, eps=1e-4, scale=True):
    """TRL 0.18's advantage: (r - group mean) / (group std + eps); std uses Bessel's correction."""
    r = np.asarray(rewards, dtype=float).reshape(-1, G)
    a = r - r.mean(1, keepdims=True)
    return (a / (r.std(1, ddof=1, keepdims=True) + eps) if scale else a).reshape(-1)


def polarity_weights(correct, alpha):
    if not 0 <= alpha <= 1: raise ValueError("alpha must be in [0, 1]")
    return 2 * (alpha * correct + (1 - alpha) * (1 - correct))


def apply_feedback(estimator, adv, correct, w):
    """Advantages used in the loss. `adv`: group-normalised advantages; `correct`: 0/1 per response."""
    if estimator == "weighted_grpo": return adv * polarity_weights(correct, w)
    if estimator == "raw":
        r = correct.detach().cpu().numpy() if hasattr(correct, "detach") else correct
        a = coefficients(np.asarray(r, dtype=float), w)
        return adv.new_tensor(a) if hasattr(adv, "new_tensor") else a
    raise ValueError(f"unknown estimator {estimator!r}; expected one of {ESTIMATORS}")


def format_advantages(f, finished, G):
    """Phi: within each group of G, the format reward f minus its mean over the group's finished responses,
    for finished responses; 0 for truncated ones, whose answer reward is already 0. The term therefore
    favours a clean structure among answers that ended, not ending itself, and a group with fewer than two
    finished responses gets 0. Centred, not divided by the group std, so beta * Phi stays a small bonus."""
    f, d = np.asarray(f, dtype=float).reshape(-1, G), np.asarray(finished, dtype=bool).reshape(-1, G)
    m = np.where(d, f, 0).sum(1, keepdims=True) / np.maximum(d.sum(1, keepdims=True), 1)
    return np.where(d, f - m, 0.0).reshape(-1)


def feedback_stats(adv, correct, G=None):
    """Logged per batch: mean |A| on correct and on incorrect responses, the share of zero
    advantages, and (with complete groups of size G) the shares of all-correct/all-wrong groups."""
    a, c = np.asarray(adv, dtype=float), np.asarray(correct, dtype=float)
    out = {"pos_mass": float(np.abs(a[c == 1]).sum() / len(a)), "neg_mass": float(np.abs(a[c == 0]).sum() / len(a)),
           "zero_frac": float(np.mean(a == 0)), "frac_correct": float(c.mean())}
    if G and len(c) % G == 0:
        g = c.reshape(-1, G).mean(1); out |= {"all_correct_groups": float(np.mean(g == 1)), "all_wrong_groups": float(np.mean(g == 0))}
    return out
