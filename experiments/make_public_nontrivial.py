"""Alias for creating non-trivial public-data Pareto benchmarks.

This wrapper keeps the paper's reproduction commands dataset-neutral while
reusing the implementation in `make_kuairec_nontrivial.py`.
"""

from make_kuairec_nontrivial import main


if __name__ == "__main__":
    main()
