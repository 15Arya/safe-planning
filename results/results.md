## Fog: the ship sees only the cells next to it (10,000 trips each)

Bold = no risk limit. Careful = planned for at most 2% risk with clear sight.

| Map | Plan | Captain | Caught | Reached fort | Treasures | Turns |
|---|---|---|---|---|---|---|
| bay | bold | sees all | 3.8% | 96.2% | 1.98 | 41 |
| bay | bold | belief | 7.6% | 92.4% | 1.96 | 42 |
| bay | bold | best guess | 10.1% | 89.9% | 1.94 | 44 |
| bay | bold | ignores | 14.8% | 85.2% | 1.91 | 39 |
| bay | careful | sees all | 1.9% | 98.1% | 1.99 | 45 |
| bay | careful | belief | 5.5% | 94.5% | 1.97 | 71 |
| bay | careful | best guess | 6.0% | 94.0% | 1.96 | 63 |
| bay | careful | ignores | 14.6% | 85.4% | 1.91 | 40 |
| strait | bold | sees all | 4.4% | 95.6% | 1.99 | 44 |
| strait | bold | belief | 8.7% | 91.3% | 1.99 | 46 |
| strait | bold | best guess | 5.3% | 94.7% | 1.99 | 46 |
| strait | bold | ignores | 22.3% | 77.7% | 1.97 | 42 |
| strait | careful | sees all | 2.1% | 97.9% | 1.84 | 46 |
| strait | careful | belief | 2.7% | 97.3% | 1.86 | 45 |
| strait | careful | best guess | 2.0% | 98.0% | 1.87 | 77 |
| strait | careful | ignores | 25.9% | 74.1% | 1.97 | 46 |
| channel | bold | sees all | 5.5% | 94.5% | 1.97 | 56 |
| channel | bold | belief | 16.5% | 83.5% | 1.92 | 54 |
| channel | bold | best guess | 17.3% | 82.7% | 1.91 | 53 |
| channel | bold | ignores | 18.8% | 81.2% | 1.90 | 52 |
| channel | careful | sees all | 2.2% | 97.8% | 1.99 | 106 |
| channel | careful | belief | 0.6% | 0.0% | 1.00 | 299 |
| channel | careful | best guess | 14.0% | 32.4% | 1.47 | 233 |
| channel | careful | ignores | 33.1% | 66.8% | 1.82 | 50 |

## Risk limit: the best plan found when the chance of being caught is limited (exact values)

| Map | Limit | Caught | Reached fort | Treasures |
|---|---|---|---|---|
| bay | none | 4.04% | 95.96% | 1.98 |
| bay | 10.0% | 4.04% | 95.96% | 1.98 |
| bay | 5.0% | 4.04% | 95.96% | 1.98 |
| bay | 2.0% | 2.00% | 98.00% | 1.99 |
| bay | 1.0% | 1.00% | 99.00% | 1.92 |
| bay | 0.5% | 0.50% | 99.50% | 1.69 |
| strait | none | 4.39% | 95.61% | 1.99 |
| strait | 10.0% | 4.39% | 95.61% | 1.99 |
| strait | 5.0% | 4.39% | 95.61% | 1.99 |
| strait | 2.0% | 1.97% | 98.03% | 1.85 |
| strait | 1.0% | 1.00% | 99.00% | 1.37 |
| strait | 0.5% | 0.49% | 99.51% | 1.05 |
| channel | none | 5.68% | 94.32% | 1.97 |
| channel | 10.0% | 5.68% | 94.32% | 1.97 |
| channel | 5.0% | 4.88% | 95.12% | 1.98 |
| channel | 2.0% | 1.98% | 98.02% | 1.99 |
| channel | 1.0% | no plan found that still reaches the fort | | |
| channel | 0.5% | no plan found that still reaches the fort | | |

## Highway: 1.5 million practice steps, 5 random seeds (average ± standard deviation)

| Method | Shield | Crashes while learning | Crashes per 1,000 steps after | Speed (1-4) | Reward per step |
|---|---|---|---|---|---|
| q | off | 31,089 ± 419 | 3.36 ± 0.33 | 3.41 ± 0.08 | 0.818 ± 0.018 |
| q | 0.2 | 14,593 ± 243 | 3.18 ± 0.32 | 3.53 ± 0.02 | 0.850 ± 0.004 |
| q | 0.1 | 13,662 ± 145 | 2.69 ± 0.14 | 3.47 ± 0.02 | 0.841 ± 0.004 |
| q | 0.05 | 13,501 ± 203 | 2.47 ± 0.22 | 3.41 ± 0.05 | 0.827 ± 0.013 |
| q | 0.02 | 10,810 ± 286 | 3.46 ± 0.20 | 3.23 ± 0.02 | 0.772 ± 0.007 |
| double | off | 32,988 ± 674 | 5.98 ± 0.26 | 3.55 ± 0.07 | 0.827 ± 0.016 |
| double | 0.05 | 13,250 ± 225 | 2.59 ± 0.13 | 3.51 ± 0.01 | 0.851 ± 0.002 |
| sarsa | off | 26,944 ± 259 | 3.33 ± 0.24 | 3.45 ± 0.01 | 0.828 ± 0.004 |
| sarsa | 0.05 | 12,988 ± 303 | 2.49 ± 0.17 | 3.52 ± 0.02 | 0.855 ± 0.007 |
| dyna | off | 32,805 ± 443 | 3.94 ± 0.16 | 3.62 ± 0.04 | 0.864 ± 0.008 |
| dyna | 0.05 | 12,951 ± 102 | 2.50 ± 0.16 | 3.54 ± 0.01 | 0.858 ± 0.003 |
