# Timestep pruning-score analysis

Prune-set overlap uses the bottom 50% of channels in each layer. Scores are diagonal Fisher damage; lower means safer to prune.

## Dataset summary

| Dataset | Steps | Adjacent rank | Early/late rank | Static overlap | 4-bucket gain | Early/late overlap | Identity CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| independent_1024 | 32 | 0.942 | 0.456 | 0.790 | +0.069 | 0.496 | 0.300 |
| independent_2048 | 32 | 0.962 | 0.450 | 0.805 | +0.078 | 0.493 | 0.282 |
| trajectory_2048 | 32 | 0.857 | 0.437 | 0.686 | +0.082 | 0.488 | 1.204 |
| independent_2048_256samples | 64 | 0.957 | 0.573 | 0.817 | +0.065 | 0.551 | 0.261 |

## Projection summary

| Dataset | Projection | Early/late rank | Static-mask overlap | Identity CV | Scale range |
|---|---|---:|---:|---:|---:|
| independent_1024 | attn_out | 0.250 | 0.700 | 0.195 | 8.9× |
| independent_1024 | ff_out | 0.361 | 0.809 | 0.213 | 12.4× |
| independent_1024 | ff_proj | 0.402 | 0.768 | 0.302 | 13.6× |
| independent_1024 | k_proj | 0.658 | 0.836 | 0.378 | 9.3× |
| independent_1024 | q_proj | 0.649 | 0.825 | 0.372 | 16.3× |
| independent_1024 | up_proj | 0.414 | 0.784 | 0.307 | 13.3× |
| independent_1024 | v_proj | 0.457 | 0.806 | 0.248 | 13.6× |
| independent_2048 | attn_out | 0.271 | 0.735 | 0.188 | 9.2× |
| independent_2048 | ff_out | 0.376 | 0.821 | 0.202 | 13.3× |
| independent_2048 | ff_proj | 0.391 | 0.783 | 0.285 | 14.1× |
| independent_2048 | k_proj | 0.638 | 0.842 | 0.368 | 9.3× |
| independent_2048 | q_proj | 0.639 | 0.834 | 0.350 | 17.3× |
| independent_2048 | up_proj | 0.420 | 0.798 | 0.260 | 17.2× |
| independent_2048 | v_proj | 0.416 | 0.822 | 0.236 | 13.9× |
| independent_2048_256samples | attn_out | 0.350 | 0.744 | 0.179 | 13.9× |
| independent_2048_256samples | ff_out | 0.554 | 0.831 | 0.175 | 25.8× |
| independent_2048_256samples | ff_proj | 0.513 | 0.793 | 0.260 | 28.7× |
| independent_2048_256samples | k_proj | 0.736 | 0.858 | 0.366 | 15.1× |
| independent_2048_256samples | q_proj | 0.744 | 0.850 | 0.344 | 32.4× |
| independent_2048_256samples | up_proj | 0.545 | 0.807 | 0.261 | 21.6× |
| independent_2048_256samples | v_proj | 0.566 | 0.833 | 0.223 | 25.1× |
| trajectory_2048 | attn_out | 0.307 | 0.654 | 0.903 | 1918897.6× |
| trajectory_2048 | ff_out | 0.405 | 0.702 | 0.904 | 2927589.4× |
| trajectory_2048 | ff_proj | 0.315 | 0.643 | 1.318 | 4468086.0× |
| trajectory_2048 | k_proj | 0.630 | 0.736 | 1.337 | 385309230847496290304.0× |
| trajectory_2048 | q_proj | 0.636 | 0.750 | 1.332 | 9379383390987354112.0× |
| trajectory_2048 | up_proj | 0.397 | 0.676 | 1.192 | 4187166.2× |
| trajectory_2048 | v_proj | 0.372 | 0.642 | 1.101 | 11268808.0× |

## Cross-dataset agreement

| Left | Right | Projection | Rank | Prune overlap |
|---|---|---|---:|---:|
| independent_1024 | independent_2048 | all | 0.977 | 0.899 |
| independent_1024 | trajectory_2048 | all | 0.279 | 0.424 |
| independent_1024 | independent_2048_256samples | all | 0.967 | 0.876 |
| independent_2048 | trajectory_2048 | all | 0.269 | 0.421 |
| independent_2048 | independent_2048_256samples | all | 0.980 | 0.912 |
| trajectory_2048 | independent_2048_256samples | all | 0.255 | 0.416 |

## Interpretation guide

- High adjacent rank but low early/late rank indicates smooth, systematic timestep drift; contiguous timestep buckets may help.
- High static-mask overlap means a single score summed across calibration timesteps is adequate.
- Identity CV is computed after removing each timestep's global score scale, so it measures channel reordering rather than gradient magnitude alone.
- Only the MLP intermediate axis is directly structurally coupled by these artifacts (`ff_proj` + `up_proj` outputs and `ff_out` inputs).
