"""Task 3.2: shadow-model membership inference attack (Shokri et al. 2017) and its statistics."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def confidence_features(probabilities, labels):
    """What the attacker sees: the confidence vector, the true class and the resulting loss."""
    own = probabilities[np.arange(len(labels)), labels]
    ordered = np.sort(probabilities, axis=1)[:, ::-1]
    floor = np.finfo("float32").eps
    loss = -np.log(np.clip(own, floor, None))
    entropy = -(probabilities * np.log(np.clip(probabilities, floor, None))).sum(axis=1)
    classes = np.eye(probabilities.shape[1])[labels]
    return np.column_stack([ordered, own, loss, entropy, classes])


def attack_auc(member_scores, other_scores):
    """Equation 11: probability that a member scores above a non-member, ties counting one half."""
    ranks = rankdata(np.concatenate([member_scores, other_scores]))
    m, n = len(member_scores), len(other_scores)
    return float((ranks[:m].sum() - m * (m + 1) / 2) / (m * n))


def true_positive_rate_at(member_scores, other_scores, false_positive_rate):
    threshold = np.quantile(other_scores, 1 - false_positive_rate, method="higher")
    return float((member_scores > threshold).mean())


def matched_samples(members, others, labels, count, rng):
    """Members and non-members with the same number of samples from each class."""
    classes = np.unique(labels)
    pools = [(members[labels[members] == c], others[labels[others] == c]) for c in classes]
    room = np.array([min(len(a), len(b)) for a, b in pools])
    wanted = np.zeros(len(classes), dtype=int)
    remaining = min(count, int(room.sum()))
    while remaining > 0:                                   # equal shares, limited by the smaller pool
        open_classes = np.flatnonzero(wanted < room)
        share = max(1, remaining // len(open_classes))
        for c in open_classes:
            add = min(share, room[c] - wanted[c], remaining)
            wanted[c] += add
            remaining -= add
    pick = [(rng.choice(a, n, replace=False), rng.choice(b, n, replace=False)) for (a, b), n in zip(pools, wanted)]
    return np.concatenate([a for a, _ in pick]), np.concatenate([b for _, b in pick])


def shadow_split(train, labels, rng):
    """Random halves of the training pixels, class by class, for one shadow model."""
    inside, outside = [], []
    for c in np.unique(labels[train]):
        pool = rng.permutation(train[labels[train] == c])
        inside.append(pool[:(len(pool) + 1) // 2])
        outside.append(pool[(len(pool) + 1) // 2:])
    return np.sort(np.concatenate(inside)), np.sort(np.concatenate(outside))


def membership_attack(target, shadows, scores, labels, members, others, cfg, rng, seed) -> dict:
    """Train the attack on shadow models and apply it to the target classifier.

    `target` and the first entry of each shadow map component scores to class
    confidences. The other two entries are the known members and non-members of
    that shadow model.
    """
    inputs, truth = [], []
    for shadow, inside, outside in shadows:
        a, b = matched_samples(inside, outside, labels, cfg.samples, rng)
        for chosen, flag in ((a, 1), (b, 0)):
            inputs.append(confidence_features(shadow(scores[chosen]), labels[chosen]))
            truth.append(np.full(len(chosen), flag))
    attacker = make_pipeline(StandardScaler(), LogisticRegression(C=cfg.attack_regularisation, max_iter=1000,
                                                                  random_state=seed))
    attacker.fit(np.concatenate(inputs), np.concatenate(truth))

    a, b = matched_samples(members, others, labels, cfg.samples, rng)
    member = attacker.predict_proba(confidence_features(target(scores[a]), labels[a]))[:, 1]
    other = attacker.predict_proba(confidence_features(target(scores[b]), labels[b]))[:, 1]
    return {"mia_auc": attack_auc(member, other), "mia_member_scores": member.tolist(),
            "mia_other_scores": other.tolist()}


def attack_statistics(member, other, cfg, rng) -> dict:
    """Bootstrap interval, two-sided permutation test and TPR at a low false positive rate."""
    member, other = np.asarray(member), np.asarray(other)
    auc = attack_auc(member, other)
    resampled = [attack_auc(rng.choice(member, len(member)), rng.choice(other, len(other)))
                 for _ in range(cfg.bootstrap)]
    tail = (1 - cfg.confidence) / 2
    low, high = np.quantile(resampled, [tail, 1 - tail])
    ranks = rankdata(np.concatenate([member, other]))
    m, n = len(member), len(other)
    shuffled = np.array([(rng.permutation(ranks)[:m].sum() - m * (m + 1) / 2) / (m * n)
                         for _ in range(cfg.permutations)])
    extreme = (np.abs(shuffled - 0.5) >= abs(auc - 0.5)).sum()
    return {"auc": auc, "interval_low": float(low), "interval_high": float(high),
            "p_value": float((extreme + 1) / (cfg.permutations + 1)),
            "tpr_at_low_fpr": true_positive_rate_at(member, other, cfg.false_positive_rate),
            "members": m, "non_members": n, "warning": bool(auc > cfg.warning_auc)}
