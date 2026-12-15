"""Score routing against separately supplied labels over matched case IDs."""

from app.registry import SPECIALIST_REGISTRY


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score_routing(reference, predictions):
    if not reference or reference.keys() != predictions.keys():
        raise ValueError("Supply predictions or explicit empty predictions for each labeled case.")
    roles = set(SPECIALIST_REGISTRY)
    results = {role: {"tp": 0, "fp": 0, "fn": 0} for role in sorted(roles)}
    exact = 0
    under = 0
    over = 0
    for key, expected in reference.items():
        actual = predictions[key]
        required = set(expected["required"])
        acceptable = set(expected["acceptable"])
        selected = set(actual)
        if not required <= acceptable <= roles or not selected <= roles:
            raise ValueError("Invalid specialty reference or prediction.")
        exact += selected == required
        under += bool(required - selected)
        over += bool(selected - acceptable)
        for role in roles:
            results[role]["tp"] += role in selected & required
            results[role]["fp"] += role in selected - required
            results[role]["fn"] += role in required - selected
    for counts in results.values():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        counts["precision"] = ratio(tp, tp + fp)
        counts["recall"] = ratio(tp, tp + fn)
        counts["f1"] = ratio(2 * tp, 2 * tp + fp + fn)
    tp, fp, fn = (sum(c[key] for c in results.values()) for key in ("tp", "fp", "fn"))
    defined = [c["f1"] for c in results.values() if c["f1"] is not None]
    return {"cases": len(reference), "roles": results, "micro_precision": ratio(tp,tp+fp),
            "micro_recall": ratio(tp,tp+fn), "micro_f1": ratio(2*tp,2*tp+fp+fn),
            "macro_f1": ratio(sum(defined),len(defined)), "macro_f1_roles": len(defined),
            "exact_required_match": exact/len(reference), "under_routed": under, "over_routed": over}
