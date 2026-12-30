"""Prints the outputs of several benchmarks as one Markdown table, in milliseconds.

Several outputs of the same benchmark become one column, with the median times.

Usage: python table.py <output of a benchmark> [<output of another> ...]
"""
import statistics
import sys


def read(path):
    """The first comment of the file, and {operation: milliseconds}."""
    title, times = None, {}
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.startswith("#"):
                title = title or line[1:].strip()
            elif "\t" in line:
                name, ms = line.rsplit("\t", 1)
                times[name] = float(ms)
    if not times:
        sys.exit(f"{path}: no results")
    return title or path, times


def main(paths):
    columns = {}  # {title: {operation: [milliseconds of each run]}}
    for title, times in map(read, paths):
        column = columns.setdefault(title, {})
        for name, ms in times.items():
            column.setdefault(name, []).append(ms)
    names = list(dict.fromkeys(name for times in columns.values() for name in times))
    print("| | " + " | ".join(columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for name in names:
        cells = (f"{statistics.median(times[name]):.3g} ms" if name in times else ""
                 for times in columns.values())
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
