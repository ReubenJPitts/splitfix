"""Command line: python -m splitfix "George RR Martin" "JeanPierre Dupont" [-k 3] [--explain]"""

import argparse

from .splitter import BayesianSplitter


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="splitfix", description=__doc__)
    ap.add_argument("names", nargs="+")
    ap.add_argument("-k", type=int, default=3, help="number of candidates to show")
    ap.add_argument("--ckpt", help="checkpoint directory (default: the repo's best model)")
    ap.add_argument("--p-miss", type=float, default=0.1)
    ap.add_argument("--p-spurious", type=float, default=0.001)
    ap.add_argument("--explain", action="store_true", help="print the per-position table")
    args = ap.parse_args(argv)

    splitter = BayesianSplitter(args.ckpt, p_miss=args.p_miss, p_spurious=args.p_spurious)
    for name, r in zip(args.names, splitter.split_many(args.names, k=args.k)):
        if args.explain:
            splitter.explain(name)
            continue
        if r is None:
            print(f"  {name:25s} -> (rejected)")
            continue
        alts = ", ".join(f"{c.split} ({c.prob:.3f})" for c in r.candidates[1:])
        print(f"{'*' if r.changed else ' '} {name:25s} -> {r.split:28s} next: {alts}")


if __name__ == "__main__":
    main()
