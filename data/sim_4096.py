"""Simulate the 4096^2 benchmark micrographs: up to 40 non-overlapping particles per image, each fully inside the
image (512 px template box), so the valid-mode search scores every one.

    python data/sim_4096.py --molecule ribosome|apoferritin [--count 8] [--dose 50] [--noise N] [--seed 0] [--device 0]

Writes data/sim_4096_<molecule>.mrc / .json and data/density_<molecule>_512.mrc. See simlib.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import main

if __name__ == "__main__":
    main(size=4096, box=512, max_particles=40)
