# Layer-by-layer pruning analysis

Primary capture: `independent_2048_256steps`. Metrics use a 50% channel-prune threshold.
The classification is a diagnostic recommendation, not a measured quality result.

## Every transformer block

| Block | Adjacent rank | Early/late rank | Static overlap | 4-bucket gain | Identity CV | Trajectory static overlap | Diagnostic |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.951 | 0.678 | 0.836 | +0.041 | 0.814 | 0.766 | moderate-drift |
| 1 | 0.963 | 0.682 | 0.828 | +0.056 | 0.970 | 0.765 | moderate-drift |
| 2 | 0.949 | 0.673 | 0.819 | +0.043 | 0.651 | 0.752 | moderate-drift |
| 3 | 0.935 | 0.684 | 0.801 | +0.045 | 0.667 | 0.746 | moderate-drift |
| 4 | 0.910 | 0.639 | 0.786 | +0.040 | 0.581 | 0.748 | moderate-drift |
| 5 | 0.904 | 0.600 | 0.782 | +0.041 | 0.528 | 0.734 | moderate-drift |
| 6 | 0.905 | 0.614 | 0.779 | +0.042 | 0.517 | 0.737 | moderate-drift |
| 7 | 0.898 | 0.564 | 0.766 | +0.049 | 0.434 | 0.709 | moderate-drift |
| 8 | 0.907 | 0.565 | 0.786 | +0.041 | 0.434 | 0.708 | moderate-drift |
| 9 | 0.911 | 0.610 | 0.784 | +0.046 | 0.357 | 0.687 | moderate-drift |
| 10 | 0.931 | 0.602 | 0.815 | +0.043 | 0.335 | 0.681 | moderate-drift |
| 11 | 0.940 | 0.609 | 0.817 | +0.051 | 0.291 | 0.691 | moderate-drift |
| 12 | 0.950 | 0.592 | 0.816 | +0.058 | 0.269 | 0.695 | moderate-drift |
| 13 | 0.949 | 0.562 | 0.812 | +0.063 | 0.241 | 0.685 | moderate-drift |
| 14 | 0.961 | 0.579 | 0.830 | +0.058 | 0.224 | 0.695 | moderate-drift |
| 15 | 0.968 | 0.590 | 0.841 | +0.059 | 0.200 | 0.687 | static-friendly |
| 16 | 0.970 | 0.598 | 0.837 | +0.062 | 0.179 | 0.679 | moderate-drift |
| 17 | 0.976 | 0.586 | 0.846 | +0.062 | 0.179 | 0.681 | static-friendly |
| 18 | 0.976 | 0.588 | 0.835 | +0.069 | 0.172 | 0.666 | moderate-drift |
| 19 | 0.981 | 0.553 | 0.833 | +0.076 | 0.179 | 0.661 | moderate-drift |
| 20 | 0.982 | 0.539 | 0.828 | +0.081 | 0.178 | 0.670 | protect-or-bucket |
| 21 | 0.981 | 0.529 | 0.828 | +0.082 | 0.189 | 0.677 | protect-or-bucket |
| 22 | 0.980 | 0.504 | 0.818 | +0.085 | 0.188 | 0.664 | protect-or-bucket |
| 23 | 0.980 | 0.502 | 0.815 | +0.089 | 0.216 | 0.653 | protect-or-bucket |
| 24 | 0.982 | 0.487 | 0.810 | +0.094 | 0.220 | 0.647 | protect-or-bucket |
| 25 | 0.982 | 0.470 | 0.823 | +0.085 | 0.225 | 0.639 | protect-or-bucket |
| 26 | 0.981 | 0.527 | 0.817 | +0.089 | 0.246 | 0.621 | protect-or-bucket |
| 27 | 0.979 | 0.517 | 0.823 | +0.086 | 0.249 | 0.629 | protect-or-bucket |
| 28 | 0.978 | 0.467 | 0.824 | +0.085 | 0.270 | 0.629 | protect-or-bucket |
| 29 | 0.981 | 0.519 | 0.822 | +0.092 | 0.263 | 0.621 | protect-or-bucket |
| 30 | 0.984 | 0.540 | 0.833 | +0.084 | 0.263 | 0.645 | protect-or-bucket |
| 31 | 0.987 | 0.553 | 0.841 | +0.087 | 0.283 | 0.700 | static-friendly |

## Extremes

Lowest static agreement: block 7 (0.766), block 6 (0.779), block 5 (0.782), block 9 (0.784), block 8 (0.786).

Largest four-bucket gain: block 24 (+0.094), block 29 (+0.092), block 26 (+0.089), block 23 (+0.089), block 31 (+0.087).

## Per-projection extremes

| Projection | Most timestep-sensitive block | Static overlap | Best static block | Static overlap |
|---|---:|---:|---:|---:|
| attn_out | 7 | 0.634 | 19 | 0.821 |
| ff_out | 7 | 0.767 | 0 | 0.907 |
| ff_proj | 4 | 0.757 | 1 | 0.886 |
| k_proj | 7 | 0.812 | 17 | 0.896 |
| q_proj | 1 | 0.770 | 17 | 0.899 |
| up_proj | 6 | 0.756 | 1 | 0.886 |
| v_proj | 31 | 0.755 | 4 | 0.893 |

## Reading the metrics

- `Adjacent rank` measures smoothness between neighboring diffusion timesteps.
- `Early/late rank` measures full-trajectory change in channel ordering.
- `Static overlap` measures agreement between each timestep's bottom-half channels and one aggregate mask.
- `4-bucket gain` is the overlap improvement from four contiguous masks; it is not an accuracy or speed measurement.
- `Identity CV` removes timestep-wide scale first, then measures channel-identity drift.

Full values for all seven projections in all 32 blocks are in `block_projection_metrics.csv`.
