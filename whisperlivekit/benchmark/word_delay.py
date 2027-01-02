"""When each word reached the reader, from the text shown during a real-time run.

A run in real time shows a growing transcript. For each spoken word three moments
matter: when it was said, when it was first shown for good, and when the backend
committed it. The first comes from the corpus (``word_ends``), measured once by a
forced aligner, so a backend is not judged on its own timestamps.
"""
from whisperlivekit.metrics import normalize_text


def units(text, by_character):
    """The words of a text, or its characters where words have no spaces."""
    words = normalize_text(text).split()
    return list("".join(words)) if by_character else words


def _shared(first, second):
    """How many leading units two texts share."""
    count = 0
    for a, b in zip(first, second):
        if a != b:
            break
        count += 1
    return count


def _matches(reference, hypothesis):
    """``(reference index, hypothesis index)`` of the units a best alignment keeps."""
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = [[i + j if not (i and j) else 0 for j in range(columns)] for i in range(rows)]
    for i in range(1, rows):
        for j in range(1, columns):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]))
    pairs, i, j = [], rows - 1, columns - 1
    while i and j:
        if cost[i][j] == cost[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            i, j = i - 1, j - 1
            if reference[i] == hypothesis[j]:
                pairs.append((i, j))
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _withdrawn(before, after):
    """How many shown units the next text changed. A word still growing is not one."""
    kept = _shared(before, after)
    lost = len(before) - kept
    grows = lost == 1 and kept < len(after) and after[kept].startswith(before[kept])
    return 0 if grows else lost


def _settled_at(shown, final):
    """For each final unit, when it appeared and never changed again."""
    times = [None] * len(final)
    kept, later = len(final), None
    for moment, text in reversed(shown):
        still = min(kept, _shared(text, final))
        for index in range(still, kept):
            times[index] = later
        kept, later = still, moment
        if not kept:
            break
    for index in range(kept):
        times[index] = later
    return times


def word_delays(reference, word_ends, snapshots, *, by_character=False):
    """Delays of the correctly recognized words, and how much of the text was rewritten.

    ``snapshots``: ``(seconds since the audio started, committed text, whole text)``.
    Returns ``(shown, committed, rewritten)``: two lists of seconds after the end of
    each word, and the share of shown words that were later changed or withdrawn.
    """
    expected = units(reference, by_character)
    if len(expected) != len(word_ends):
        raise ValueError(f"{len(word_ends)} word times for {len(expected)} reference words")
    if not snapshots:
        return [], [], None
    committed = [(moment, units(text, by_character)) for moment, text, _ in snapshots]
    shown = [(moment, units(text, by_character)) for moment, _, text in snapshots]
    final = shown[-1][1]
    pairs = _matches(expected, final)
    settled, kept = _settled_at(shown, final), _settled_at(committed, final)
    withdrawn = sum(_withdrawn(before, after) for (_, before), (_, after) in zip(shown, shown[1:]))
    return (
        [settled[j] - word_ends[i] for i, j in pairs],
        [kept[j] - word_ends[i] for i, j in pairs if kept[j] is not None],
        withdrawn / len(final) if final else None,
    )
