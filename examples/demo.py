"""Demo of splitfix (the old `python bayesian.py`). Run after `pip install -e .`."""

from splitfix import BayesianSplitter

splitter = BayesianSplitter()
names = [
    "George RR Martin",
    "JeanPierre Dupont",
    "MariadelCarmen Garcia",
    "Mari a Garcia",
    "Van Der Berg",
    "Reuben J. Pitts",
    "petersmith",
    # "James Erskine, 14th Earl",
]
for r in splitter.split_many(names):
    if r is None:
        print("rejected")
        continue
    flag = "*" if r.changed else " "
    alts = ", ".join(f"{c.split} ({c.prob:.3f})" for c in r.candidates[1:3])
    print(f"{flag} {r.name:25s} -> {r.split:28s} next: {alts}")

splitter.explain("George RR Martin")

# with a much lower p_miss the RR stays joined, but "george r r martin" is still a candidate
strict = BayesianSplitter(p_miss=0.01)

for candidate in strict.split("George RR Martin", k=3).candidates:
    print(candidate)
