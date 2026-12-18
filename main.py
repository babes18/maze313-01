import os
import sys

# Hybrid maze shortest-path solver.
#
# Main engine: whole-grid bitset BFS.  Each maze's open cells become one
# Python int (rows padded with one wall bit so horizontal shifts cannot
# wrap); one BFS level is a handful of C-level big-int ops.  This is very
# fast when the path length is moderate relative to the grid size.
#
# Its weakness is a long winding corridor (serpentine / perfect maze):
# cost grows with path_length * grid_size, while the frontier stays a
# handful of cells wide.  Branchy mazes have frontiers that grow with
# the level.  So if the frontier is still tiny at levels 128 and 192,
# the search converts mid-flight to a flat byte-grid BFS (seeded with
# the current frontier, visited set carried over) whose cost is linear
# in visited cells.  No work is thrown away either way.
#
# Wall-free grids answer by Manhattan distance with no search at all.

_TABLE = bytes(49 if c in b".SE" else 48 for c in range(256))
_TABLE01 = bytes(1 if c == 49 else 0 for c in range(256))


def _flat_continue(grid, W, queue, dist):
    """BFS on a byte grid (1=wall/visited, 0=open, 2=exit), continuing
    from `queue` (all cells at distance `dist`).  Rows are padded with a
    wall column and the grid has wall rows top and bottom, so neighbour
    offsets +-1 / +-W never wrap."""
    append = queue.append
    head = 0
    while head < len(queue):
        dist += 1
        end = len(queue)
        while head < end:
            u = queue[head]
            head += 1
            v = u - W
            g = grid[v]
            if g == 0:
                grid[v] = 1
                append(v)
            elif g == 2:
                return dist
            v = u + W
            g = grid[v]
            if g == 0:
                grid[v] = 1
                append(v)
            elif g == 2:
                return dist
            v = u - 1
            g = grid[v]
            if g == 0:
                grid[v] = 1
                append(v)
            elif g == 2:
                return dist
            v = u + 1
            g = grid[v]
            if g == 0:
                grid[v] = 1
                append(v)
            elif g == 2:
                return dist
    return -1


def solve(maze):
    rows = maze.split(b"\n")
    R = len(rows)
    C = len(rows[0])
    si = maze.find(b"S")
    ei = maze.find(b"E")
    stride = C + 1
    sr, sc = divmod(si, stride)
    er, ec = divmod(ei, stride)
    manhattan = abs(sr - er) + abs(sc - ec)
    if manhattan == 1:
        return 1
    W = C + 1  # padded row width (one wall bit per row)
    bits = b"".join(row + b"#" for row in rows).translate(_TABLE)
    open_cells = int(bits, 2)
    if open_cells.bit_count() == R * C:
        return manhattan
    total = R * W
    sbit = 1 << (total - 1 - (sr * W + sc))
    ebit = 1 << (total - 1 - (er * W + ec))
    frontier = sbit
    unvisited = open_cells ^ sbit
    level = 0
    narrow = 0
    while frontier:
        level += 1
        frontier = (
            (frontier << 1) | (frontier >> 1) | (frontier << W) | (frontier >> W)
        ) & unvisited
        if level >= manhattan and frontier & ebit:
            return level
        unvisited ^= frontier
        if level == 128 or level == 192:
            # Corridor mazes keep a frontier a few cells wide; branchy
            # ones grow it roughly with the level.  Two narrow readings
            # on a large grid: convert to flat BFS, losing no progress.
            if R * C >= 10000 and frontier.bit_count() <= 8:
                narrow += 1
                if narrow == 2:
                    blocked = ~unvisited & ((1 << total) - 1)
                    grid = bytearray(b"\x01" * W)
                    grid += bin(blocked)[2:].zfill(total).encode().translate(_TABLE01)
                    grid += b"\x01" * W
                    grid[er * W + ec + W] = 2
                    queue = []
                    f = frontier
                    while f:
                        lsb = f & -f
                        queue.append(total - lsb.bit_length() + W)
                        f ^= lsb
                    return _flat_continue(grid, W, queue, level)
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if not names:
        data = sys.stdin.buffer.read()
        if not data.strip():
            return
        answers = [str(solve(m)) for m in data.strip(b"\n").split(b"\n\n")]
        sys.stdout.write("\n".join(answers) + "\n")
        return
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        answers = [str(solve(m)) for m in data.strip(b"\n").split(b"\n\n")]
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
