"""One GPU's process of a ``--devices`` run, started by ``ruskin.parallel.launch``: python -m ruskin._parallel_worker DIR RANK SIZE."""
import sys

from .parallel import _worker

if __name__ == "__main__":
    sys.exit(_worker(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
