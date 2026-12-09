"""Keep real checkpoints under a fixed cheap-development ranking."""


def shortlist_after(current, score, k=3):
    score = (int(score[0]), float(score[1]), int(score[2]))
    if len(current) == k and score >= current[-1]:
        return current, False, None
    ranked = sorted([*current, score])
    evicted = ranked.pop() if len(ranked) > k else None
    return ranked, True, evicted
