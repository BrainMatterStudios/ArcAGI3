"""Stdlib-only search / geometry primitives spliced into the Python-tool sandbox.

Mirrors ``segmentation.py``: intentionally self-contained -- standard library
only, no project imports and no ``from __future__`` import -- so its source can be
spliced verbatim into the Python-tool sandbox bootstrap (via ``inspect.getsource``)
where project packages are not importable. Every public helper is also exposed
directly in the sandbox globals so the analyzer model can call ``bfs_path(...)``,
``flood_fill(...)``, ``diff_frames(...)`` etc. without re-implementing them each
turn. Keeping search correct here avoids buggy model-authored BFS wasting scarce
context tokens and in-game actions (which the RHAE metric squares).
"""

import collections
import hashlib
import heapq


def neighbors(r, c, diag=False):
    """4- or 8-connected neighbor coordinates of ``(r, c)`` as ``(row, col)`` tuples."""
    out = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
    if diag:
        out.extend([(r - 1, c - 1), (r - 1, c + 1), (r + 1, c - 1), (r + 1, c + 1)])
    return out


def bfs_path(start, goal, passable, diag=False):
    """Shortest unweighted path (list of ``(row, col)``) from ``start`` to ``goal``.

    ``passable(r, c)`` returns True for traversable cells. ``start``/``goal`` are
    ``(row, col)`` pairs. Returns the inclusive path, or ``None`` if ``goal`` is
    unreachable (the goal cell must itself be passable).
    """
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return [start]
    if not passable(goal[0], goal[1]):
        return None
    seen = {start}
    prev = {}
    queue = collections.deque([start])
    while queue:
        cur = queue.popleft()
        for nb in neighbors(cur[0], cur[1], diag):
            if nb in seen or not passable(nb[0], nb[1]):
                continue
            seen.add(nb)
            prev[nb] = cur
            if nb == goal:
                path = [nb]
                while path[-1] != start:
                    path.append(prev[path[-1]])
                path.reverse()
                return path
            queue.append(nb)
    return None


def flood_fill(seed, match, diag=False):
    """Set of ``(row, col)`` reachable from ``seed`` where ``match(r, c)`` is True.

    Includes ``seed`` itself (returns an empty set if the seed does not match).
    """
    seed = (int(seed[0]), int(seed[1]))
    if not match(seed[0], seed[1]):
        return set()
    out = {seed}
    stack = [seed]
    while stack:
        cur = stack.pop()
        for nb in neighbors(cur[0], cur[1], diag):
            if nb not in out and match(nb[0], nb[1]):
                out.add(nb)
                stack.append(nb)
    return out


def shortest_path(start, goal, passable, diag=False, cost=None):
    """Least-cost path (list of ``(row, col)``) from ``start`` to ``goal``.

    With no ``cost`` this is BFS (identical to :func:`bfs_path`). Provide
    ``cost(r, c)`` returning the positive cost to enter a cell to run Dijkstra
    instead. Returns the inclusive path, or ``None`` if unreachable.
    """
    if cost is None:
        return bfs_path(start, goal, passable, diag)
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if not passable(goal[0], goal[1]):
        return None
    dist = {start: 0.0}
    prev = {}
    pq = [(0.0, start)]
    while pq:
        d, cur = heapq.heappop(pq)
        if cur == goal:
            path = [cur]
            while path[-1] != start:
                path.append(prev[path[-1]])
            path.reverse()
            return path
        if d > dist.get(cur, float("inf")):
            continue
        for nb in neighbors(cur[0], cur[1], diag):
            if not passable(nb[0], nb[1]):
                continue
            nd = d + float(cost(nb[0], nb[1]))
            if nd < dist.get(nb, float("inf")):
                dist[nb] = nd
                prev[nb] = cur
                heapq.heappush(pq, (nd, nb))
    return None


def bbox(node):
    """Bounding box ``(min_row, min_col, max_row, max_col)`` of a segmentation node.

    Accepts a node dict (uses its ``boundary`` corner points) or a raw list of
    ``[row, col]`` points. Boundary extremes are always corner points, so the box
    is exact even though only corners are stored.
    """
    pts = node["boundary"] if isinstance(node, dict) else node
    rows = [int(p[0]) for p in pts]
    cols = [int(p[1]) for p in pts]
    return (min(rows), min(cols), max(rows), max(cols))


def centroid(node):
    """Integer ``(row, col)`` center of a node's bounding box -- a MOUSE-ready target."""
    r0, c0, r1, c1 = bbox(node)
    return ((r0 + r1) // 2, (c0 + c1) // 2)


def button_rank(segmentation, shape=None):
    """Rank segmentation nodes by how button-like they are (best first).

    Returns a list of dicts ``{id, score, centroid, bbox, pixels}`` sorted by
    descending score. Compact, solid, roughly-square interior components score
    high; the background, single-pixel specks, and edge-flush HUD strips (long
    thin components hugging a grid border, e.g. score/timer bars) are
    deprioritised. ``shape`` is the ``(rows, cols)`` grid size; if omitted it is
    inferred from the node extents.
    """
    nodes = segmentation["nodes"] if isinstance(segmentation, dict) else segmentation
    if not nodes:
        return []
    if shape is not None:
        max_r = int(shape[0]) - 1
        max_c = int(shape[1]) - 1
    else:
        max_r = max(bbox(n)[2] for n in nodes)
        max_c = max(bbox(n)[3] for n in nodes)
    # Background = the single largest component (fills most of the board).
    bg_id = max(nodes, key=lambda n: int(n.get("pixels", 0)))["id"]
    ranked = []
    for n in nodes:
        r0, c0, r1, c1 = bbox(n)
        h = (r1 - r0) + 1
        w = (c1 - c0) + 1
        pix = int(n.get("pixels", 0))
        area = h * w
        fill = pix / area if area else 0.0
        long_side = max(h, w)
        short_side = max(1, min(h, w))
        aspect = long_side / short_side
        touches = int(r0 <= 0) + int(c0 <= 0) + int(r1 >= max_r) + int(c1 >= max_c)
        score = fill + (1.0 / aspect)  # solid + square-ish beats long strips
        if n["id"] == bg_id:
            score -= 5.0  # never the background
        if area <= 1:
            score -= 2.0  # ignore single-pixel specks
        if touches >= 1 and aspect >= 3.0:
            score -= 2.0  # edge-flush thin strip == HUD bar
        if touches >= 3:
            score -= 1.5  # frame / border component
        ranked.append(
            {
                "id": n["id"],
                "score": round(score, 4),
                "centroid": centroid(n),
                "bbox": (r0, c0, r1, c1),
                "pixels": pix,
            }
        )
    ranked.sort(key=lambda d: d["score"], reverse=True)
    return ranked


def _as_segmentation(frame):
    """Coerce a FrameView / segmentation dict / raw grid to a segmentation dict."""
    seg = getattr(frame, "segmentation", None)
    if seg is not None:
        return seg
    if isinstance(frame, dict) and "nodes" in frame:
        return frame
    if isinstance(frame, (list, tuple)):
        seg_fn = globals().get("segment_layer")
        if seg_fn is None:
            raise ValueError(
                "segment_layer unavailable; pass a FrameView or segmentation dict."
            )
        return seg_fn(frame, globals().get("COLOR_CHARS", ""))
    raise TypeError("diff_frames expects a FrameView, segmentation dict, or grid.")


def diff_frames(a, b):
    """Object-level diff between two frames, matched by translation-invariant hash.

    Accepts FrameViews, segmentation dicts, or raw grids. Returns a dict:
      - ``appeared``:    nodes present in ``b`` but not ``a``
      - ``disappeared``: nodes present in ``a`` but not ``b``
      - ``moved``:       ``[{hash, from, to}]`` for objects whose centroid shifted
      - ``changed``:     True if anything appeared, disappeared, or moved

    Objects are matched by ``hash`` (color + translation-normalized shape), so a
    moved-but-unchanged object shows up under ``moved`` rather than as an
    appear/disappear pair.
    """
    sa = _as_segmentation(a)
    sb = _as_segmentation(b)
    by_a = collections.defaultdict(list)
    by_b = collections.defaultdict(list)
    for n in sa["nodes"]:
        by_a[n["hash"]].append(n)
    for n in sb["nodes"]:
        by_b[n["hash"]].append(n)
    appeared = []
    disappeared = []
    moved = []
    for h, group in by_b.items():
        if h not in by_a:
            appeared.extend(group)
    for h, group in by_a.items():
        if h not in by_b:
            disappeared.extend(group)
    for h in set(by_a) & set(by_b):
        src = sorted(centroid(n) for n in by_a[h])
        dst = sorted(centroid(n) for n in by_b[h])
        for p_from, p_to in zip(src, dst):
            if p_from != p_to:
                moved.append({"hash": h, "from": p_from, "to": p_to})
    changed = bool(appeared or disappeared or moved)
    return {
        "appeared": appeared,
        "disappeared": disappeared,
        "moved": moved,
        "changed": changed,
    }


def _grid_of(frame):
    for attr in ("_grid", "grid"):
        grid = getattr(frame, attr, None)
        if grid:
            return grid
    if isinstance(frame, (list, tuple)):
        return frame
    text = getattr(frame, "ascii", None)
    if text is not None:
        return text
    return frame


def state_hash(frame):
    """Stable short hex digest of a frame's grid, for visited-state dedup.

    Accepts a FrameView, a raw grid (list of rows), or an ascii string. Identical
    board contents always hash to the same value, so it can key a ``visited`` set
    during search to avoid re-exploring states.
    """
    grid = _grid_of(frame)
    if isinstance(grid, str):
        payload = grid.encode()
    else:
        payload = repr([list(row) for row in grid]).encode()
    return hashlib.sha1(payload).hexdigest()[:16]
