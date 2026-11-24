"""Simulate the 256^2 benchmark images: one centered particle per image (particle-box search, 256 px template box).

    python data/sim_256.py --molecule ribosome|apoferritin [--count 8] [--dose 50] [--noise N] [--seed 0] [--device 0]

Writes data/sim_256_<molecule>.mrc / .json and data/density_<molecule>_256.mrc. See simlib.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simlib import main

if __name__ == "__main__":
    main(size=256, box=256, max_particles=1)
