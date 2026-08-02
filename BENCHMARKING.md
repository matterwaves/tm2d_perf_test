# Benchmarking

Run the test repeatedly and store both run and total times:

```bash
python3 benchmark.py atomic 256 256 8 C1 1 0 --trials 10 --cooldown 5
```

This example writes `atomic_256_256_8_C1_1_0_T10_C5.json`. Use `--output`
(or `-o`) to override the generated filename.

`--cooldown` is the number of seconds between trials. Zero is suitable for
throughput testing; 5--30 seconds may reduce thermal carryover, but the useful
value depends on the GPU and cooling system.

Plot one or more result files:

```bash
python3 plot_benchmarks.py atomic_256.json density_256.json
python3 plot_benchmarks.py atomic_256.json --output benchmark.png
python3 plot_benchmarks.py atomic_256.json --total_time
```

The plot uses run time by default. Pass `--total_time` to plot total time instead.
With multiple input files, a second panel compares conditions using mean ± sample
standard deviation. The overall title lists the input JSON filenames in order.
