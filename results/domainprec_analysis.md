# Domain-aware mixed precision on math and code data

Positive difference = the first condition is closer to the original model (lower KL).

| Test | KL difference | p |
|---|---|---|
| L1 uniform4_loud vs uniform4 (all items) | +0.01705 | 0.0001 |
| D1 math: tiered vs prune (target) | +0.28373 | 0.0001 |
| D2 math: tiered vs prune (other) | +0.53617 | 0.0001 |
| D3 math: tiered vs random (target) | +0.03568 | 0.0001 |
| D4 math: tiered vs uniform8 (target) | -0.00851 | 0.0001 |
| L2 math: tiered_loud vs tiered (target) | +0.00645 | 0.0001 |
| D1 code: tiered vs prune (target) | +0.12934 | 0.0001 |
| D2 code: tiered vs prune (other) | +0.65733 | 0.0001 |
| D3 code: tiered vs random (target) | +0.01219 | 0.0001 |
| D4 code: tiered vs uniform8 (target) | -0.06070 | 0.0001 |
| L2 code: tiered_loud vs tiered (target) | +0.00483 | 0.0001 |

## Perplexity per evaluation set

| Condition | Memory, math plan | Memory, code plan | gsm8k | math_comp | mbpp | humaneval | wikitext |
|---|---|---|---|---|---|---|---|
| original | 100% | 100% | 5.949 | 3.262 | 3.955 | 3.168 | 10.284 |
| math/tiered | 64.5% | – | 6.006 | 3.278 | 4.021 | 3.187 | 10.439 |
| math/two_tier | 64.8% | – | 6.007 | 3.278 | 4.020 | 3.188 | 10.438 |
| uniform8 | 51.6% | 51.6% | 5.948 | 3.263 | 3.947 | 3.168 | 10.287 |
| uniform4 | 26.6% | 26.6% | 6.250 | 3.374 | 4.496 | 3.265 | 10.701 |
| math/random_s0 | 64.5% | – | 6.190 | 3.355 | 4.432 | 3.247 | 10.552 |
| math/random_s1 | 64.5% | – | 6.175 | 3.342 | 4.423 | 3.241 | 10.526 |
| math/random_s2 | 64.5% | – | 6.213 | 3.349 | 4.417 | 3.247 | 10.536 |
| math/prune | 64.4% | – | 7.867 | 4.085 | 5.589 | 4.137 | 40.189 |
| math/tiered_loud | 64.9% | – | 5.963 | 3.266 | 4.006 | 3.173 | 10.417 |
| uniform4_loud | 28.1% | 28.1% | 6.145 | 3.341 | 4.393 | 3.230 | 10.614 |
| code/tiered | – | 57.9% | 6.160 | 3.337 | 4.319 | 3.238 | 10.540 |
| code/two_tier | – | 58.0% | 6.162 | 3.337 | 4.321 | 3.238 | 10.539 |
| code/random_s0 | – | 57.9% | 6.216 | 3.365 | 4.433 | 3.257 | 10.582 |
| code/random_s1 | – | 57.9% | 6.158 | 3.357 | 4.466 | 3.249 | 10.552 |
| code/random_s2 | – | 57.9% | 6.135 | 3.349 | 4.372 | 3.225 | 10.536 |
| code/prune | – | 57.9% | 12.727 | 4.465 | 4.697 | 3.849 | 44.965 |
| code/tiered_loud | – | 58.1% | 6.120 | 3.326 | 4.316 | 3.224 | 10.513 |
