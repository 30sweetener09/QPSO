# Member 3: CLPSO, DMS-PSO and GWO at D = 10

Mean (Std) of the error f(x) - f* over 30 independent runs per function.
Errors below 1e-8 are reported as 0, and Std divides by the number of runs
(ddof = 0). Bold marks the lowest mean in each row; ties are all bold.

How these numbers were produced:

- They come from the evobench framework (Member 3's local project), not from
  this repository's evaluation pipeline. `algorithms/clpso.py`,
  `algorithms/dms_pso.py` and `algorithms/gwo.py` are ports of the evobench
  implementations: with the same function, seed and budget they return
  bit-identical best solutions (checked on 81 cases from CEC2017 and CEC2022).
- Benchmark functions: a NumPy port of the official CEC2017 and CEC2022 C code,
  checked against the compiled official code (largest difference 1e-10 on
  CEC2017 and 4e-14 on CEC2022).
- A run stops once its error drops below 1e-8. This does not change the
  statistics, because such errors are reported as 0 anyway.
- Run seeds depend only on (suite, function, D, run), so the three algorithms
  see the same 30 seeds on each function.
- Parameters are the defaults in the algorithm modules: CLPSO swarm of 10 at
  D = 10, DMS-PSO 10 sub-swarms of 3, GWO 30 wolves.

## CEC2017, D = 10 (MaxFES = 100,000)

| F | CLPSO | DMS-PSO | GWO |
|---|---|---|---|
| 1 | **2.28E+02 (4.45E+02)** | 1.11E+03 (1.13E+03) | 2.06E+07 (8.98E+07) |
| 3 | **0.00E+00 (0.00E+00)** | **0.00E+00 (0.00E+00)** | 1.07E+03 (1.43E+03) |
| 4 | 2.59E+00 (2.30E+00) | **3.35E-01 (1.41E-01)** | 1.86E+01 (1.85E+01) |
| 5 | **4.59E+00 (1.27E+00)** | 4.94E+00 (2.28E+00) | 1.26E+01 (7.11E+00) |
| 6 | **0.00E+00 (0.00E+00)** | 1.18E-08 (6.38E-08) | 1.10E+00 (1.72E+00) |
| 7 | **1.46E+01 (1.55E+00)** | 1.60E+01 (1.45E+00) | 3.23E+01 (1.06E+01) |
| 8 | **4.61E+00 (1.65E+00)** | 5.14E+00 (2.90E+00) | 1.44E+01 (6.31E+00) |
| 9 | **0.00E+00 (0.00E+00)** | **0.00E+00 (0.00E+00)** | 2.44E+01 (3.50E+01) |
| 10 | **1.38E+02 (8.68E+01)** | 1.66E+02 (1.29E+02) | 4.77E+02 (2.84E+02) |
| 11 | 3.07E+00 (1.17E+00) | **2.37E+00 (2.35E+00)** | 1.75E+02 (7.87E+02) |
| 12 | **9.38E+03 (6.44E+03)** | 9.51E+03 (7.68E+03) | 6.35E+05 (7.68E+05) |
| 13 | **5.91E+02 (1.86E+03)** | 3.48E+03 (4.07E+03) | 8.89E+03 (6.58E+03) |
| 14 | 5.51E+01 (4.78E+01) | **3.14E+01 (1.82E+01)** | 7.61E+02 (1.38E+03) |
| 15 | 7.87E+01 (1.29E+02) | **4.91E+01 (4.92E+01)** | 1.55E+03 (1.93E+03) |
| 16 | **9.97E+00 (2.96E+01)** | 4.19E+01 (7.11E+01) | 1.13E+02 (8.03E+01) |
| 17 | **3.84E+00 (6.84E+00)** | 2.10E+01 (1.29E+01) | 5.07E+01 (1.84E+01) |
| 18 | **1.35E+03 (1.17E+03)** | 9.74E+03 (1.19E+04) | 2.63E+04 (1.27E+04) |
| 19 | **7.43E+01 (8.60E+01)** | 1.86E+02 (4.63E+02) | 3.61E+03 (5.13E+03) |
| 20 | **7.00E-01 (3.59E+00)** | 1.30E+01 (3.49E+01) | 9.92E+01 (6.42E+01) |
| 21 | **1.37E+02 (4.60E+01)** | 1.71E+02 (5.00E+01) | 2.07E+02 (2.88E+01) |
| 22 | **8.93E+01 (2.34E+01)** | 9.75E+01 (1.60E+01) | 1.07E+02 (5.49E+00) |
| 23 | **3.07E+02 (2.99E+00)** | 3.09E+02 (3.68E+00) | 3.20E+02 (8.86E+00) |
| 24 | **1.89E+02 (9.78E+01)** | 2.64E+02 (1.07E+02) | 3.46E+02 (3.92E+01) |
| 25 | **3.87E+02 (4.14E+01)** | 4.22E+02 (2.34E+01) | 4.37E+02 (2.10E+01) |
| 26 | **2.48E+02 (8.45E+01)** | 2.90E+02 (6.21E+01) | 4.62E+02 (3.09E+02) |
| 27 | **3.92E+02 (2.30E+00)** | 3.93E+02 (4.61E+00) | 3.98E+02 (9.96E+00) |
| 28 | **3.33E+02 (7.70E+01)** | 3.73E+02 (1.45E+02) | 5.40E+02 (1.22E+02) |
| 29 | **2.56E+02 (1.16E+01)** | 2.60E+02 (1.35E+01) | 2.84E+02 (3.07E+01) |
| 30 | **1.48E+04 (1.88E+04)** | 2.08E+05 (3.77E+05) | 6.40E+05 (8.78E+05) |
| Lowest mean | 25 / 29 | 6 / 29 | 0 / 29 |

## CEC2022, D = 10 (MaxFES = 200,000)

| F | CLPSO | DMS-PSO | GWO |
|---|---|---|---|
| 1 | **0.00E+00 (0.00E+00)** | **0.00E+00 (0.00E+00)** | 8.21E+02 (1.26E+03) |
| 2 | **1.03E+00 (2.15E+00)** | 7.20E+00 (1.24E+01) | 1.49E+01 (1.42E+01) |
| 3 | **0.00E+00 (0.00E+00)** | **0.00E+00 (0.00E+00)** | 1.06E+00 (1.78E+00) |
| 4 | 7.41E+00 (2.63E+00) | **4.47E+00 (1.61E+00)** | 1.39E+01 (6.01E+00) |
| 5 | **1.74E-05 (7.55E-05)** | 2.98E-03 (1.61E-02) | 8.55E+00 (1.60E+01) |
| 6 | **1.64E+02 (2.58E+02)** | 1.72E+03 (1.76E+03) | 3.82E+03 (2.30E+03) |
| 7 | **1.14E-03 (1.73E-03)** | 7.26E+00 (8.88E+00) | 2.76E+01 (1.02E+01) |
| 8 | **4.94E+00 (7.19E+00)** | 1.44E+01 (9.64E+00) | 2.38E+01 (7.09E+00) |
| 9 | **2.25E+02 (2.30E+01)** | 2.29E+02 (0.00E+00) | 2.53E+02 (3.21E+01) |
| 10 | **7.60E+01 (4.99E+01)** | 1.43E+02 (5.27E+01) | 1.89E+02 (9.38E+01) |
| 11 | **6.16E+00 (2.71E+01)** | 3.01E+01 (7.15E+01) | 1.68E+02 (1.83E+02) |
| 12 | 1.63E+02 (1.50E+00) | **1.63E+02 (1.92E+00)** | 1.68E+02 (1.14E+01) |
| Lowest mean | 10 / 12 | 4 / 12 | 0 / 12 |
