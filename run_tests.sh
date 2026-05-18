#! /bin/bash

python3 run.py atomic 256 256 1 C1 1
python3 run.py atomic 256 256 1 C1 4
python3 run.py atomic 256 256 4 C1 1
python3 run.py atomic 256 256 4 C1 4

python3 run.py atomic 256 512 1 C1 1
python3 run.py atomic 256 512 1 C1 4
python3 run.py atomic 256 512 4 C1 1
python3 run.py atomic 256 512 4 C1 4

#python3 run.py atomic 256 4096 1 O 1
#python3 run.py atomic 256 4096 1 O 4
#python3 run.py atomic 256 4096 4 O 1
#python3 run.py atomic 256 4096 4 O 4

python3 run.py density 256 256 1 C1 1
python3 run.py density 256 256 1 C1 4
python3 run.py density 256 256 4 C1 1
python3 run.py density 256 256 4 C1 4

python3 run.py density 256 512 1 C1 1
python3 run.py density 256 512 1 C1 4
python3 run.py density 256 512 4 C1 1
python3 run.py density 256 512 4 C1 4

#python3 run.py density 256 4096 1 O 1
#python3 run.py density 256 4096 1 O 4
#python3 run.py density 256 4096 4 O 1
#python3 run.py density 256 4096 4 O 4
