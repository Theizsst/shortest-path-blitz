"""Fastest single-source shortest path solver for make.fun's Shortest Path Blitz.

Reads one case from /input/<id>.in and writes one answer per query to
/output/<id>.out. Pure Python 3.13, standard library only.

Method: Dijkstra with a binary heap, run once per distinct query source,
stopping as soon as every target asked from that source is settled.
Duplicate (source, target) pairs share one search. All weights are exact
integers (never floats), so answers past 2**53 stay exact.
"""

import os
from heapq import heappop, heappush


def solve():
    in_dir = "/input"
    out_dir = "/output"
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    if not names:
        names = os.listdir(in_dir)
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))

    # Index-based parsing: measurably faster than iter()/next() on 100k+ ints.
    i = 0
    n = nums[i]; m = nums[i + 1]; q = nums[i + 2]; i += 3

    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = nums[i]; v = nums[i + 1]; w = nums[i + 2]; i += 3
        adj[u].append((v, w))

    # Group queries by source: source -> {target: [query indices]}.
    by_src = {}
    for qi in range(q):
        s = nums[i]; t = nums[i + 1]; i += 2
        targets = by_src.get(s)
        if targets is None:
            by_src[s] = {t: [qi]}
        else:
            idxs = targets.get(t)
            if idxs is None:
                targets[t] = [qi]
            else:
                idxs.append(qi)

    ans = [-1] * q
    # Version-stamp distance arrays: one Dijkstra per source must not pay an
    # O(N) fresh list each time (the many-sources test has ~300 sources).
    dist = [0] * n
    seen = [0] * n
    stamp = 0
    push = heappush
    pop = heappop
    for s, targets in by_src.items():
        if len(targets) == 1 and s in targets:
            # The only question from this source is s -> s: answer 0, no search.
            for qi in targets[s]:
                ans[qi] = 0
            continue
        stamp += 1
        dist[s] = 0
        seen[s] = stamp
        heap = [(0, s)]
        remaining = len(targets)
        while heap and remaining:
            du, u = pop(heap)
            if seen[u] != stamp or du != dist[u]:
                continue
            idxs = targets.get(u)
            if idxs is not None:
                for qi in idxs:
                    ans[qi] = du
                remaining -= 1
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = du + w
                if seen[v] != stamp or nd < dist[v]:
                    seen[v] = stamp
                    dist[v] = nd
                    push(heap, (nd, v))

    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    solve()
