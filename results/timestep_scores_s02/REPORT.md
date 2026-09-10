# Timestep pruning-score analysis

Prune-set overlap uses the bottom 20% of channels in each layer. Scores are diagonal Fisher damage; lower means safer to prune.

## Dataset summary

| Dataset | Steps | Adjacent rank | Early/late rank | Static overlap | 4-bucket gain | Early/late overlap | Identity CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| independent_1024 | 32 | 0.942 | 0.456 | 0.651 | +0.105 | 0.273 | 0.300 |
| independent_2048 | 32 | 0.962 | 0.450 | 0.677 | +0.120 | 0.265 | 0.282 |
| trajectory_2048 | 32 | 0.857 | 0.437 | 0.476 | +0.124 | 0.233 | 1.204 |
| independent_2048_256steps | 64 | 0.957 | 0.573 | 0.698 | +0.097 | 0.334 | 0.261 |

## Projection summary

| Dataset | Projection | Early/late rank | Static-mask overlap | Identity CV | Scale range |
|---|---|---:|---:|---:|---:|
| independent_1024 | attn_out | 0.250 | 0.533 | 0.195 | 8.9× |
| independent_1024 | ff_out | 0.361 | 0.678 | 0.213 | 12.4× |
| independent_1024 | ff_proj | 0.402 | 0.621 | 0.302 | 13.6× |
| independent_1024 | k_proj | 0.658 | 0.715 | 0.378 | 9.3× |
| independent_1024 | q_proj | 0.649 | 0.706 | 0.372 | 16.3× |
| independent_1024 | up_proj | 0.414 | 0.636 | 0.307 | 13.3× |
| independent_1024 | v_proj | 0.457 | 0.670 | 0.248 | 13.6× |
| independent_2048 | attn_out | 0.271 | 0.583 | 0.188 | 9.2× |
| independent_2048 | ff_out | 0.376 | 0.697 | 0.202 | 13.3× |
| independent_2048 | ff_proj | 0.391 | 0.644 | 0.285 | 14.1× |
| independent_2048 | k_proj | 0.638 | 0.730 | 0.368 | 9.3× |
| independent_2048 | q_proj | 0.639 | 0.727 | 0.350 | 17.3× |
| independent_2048 | up_proj | 0.420 | 0.657 | 0.260 | 17.2× |
| independent_2048 | v_proj | 0.416 | 0.702 | 0.236 | 13.9× |
| independent_2048_256steps | attn_out | 0.350 | 0.593 | 0.179 | 13.9× |
| independent_2048_256steps | ff_out | 0.554 | 0.712 | 0.175 | 25.8× |
| independent_2048_256steps | ff_proj | 0.513 | 0.659 | 0.260 | 28.7× |
| independent_2048_256steps | k_proj | 0.736 | 0.759 | 0.366 | 15.1× |
| independent_2048_256steps | q_proj | 0.744 | 0.760 | 0.344 | 32.4× |
| independent_2048_256steps | up_proj | 0.545 | 0.671 | 0.261 | 21.6× |
| independent_2048_256steps | v_proj | 0.566 | 0.732 | 0.223 | 25.1× |
| trajectory_2048 | attn_out | 0.307 | 0.399 | 0.903 | 1918897.6× |
| trajectory_2048 | ff_out | 0.405 | 0.499 | 0.904 | 2927589.4× |
| trajectory_2048 | ff_proj | 0.315 | 0.427 | 1.318 | 4468086.0× |
| trajectory_2048 | k_proj | 0.630 | 0.553 | 1.337 | 385309230847496290304.0× |
| trajectory_2048 | q_proj | 0.636 | 0.591 | 1.332 | 9379383390987354112.0× |
| trajectory_2048 | up_proj | 0.397 | 0.457 | 1.192 | 4187166.2× |
| trajectory_2048 | v_proj | 0.372 | 0.407 | 1.101 | 11268808.0× |

## Cross-dataset agreement

| Left | Right | Projection | Rank | Prune overlap |
|---|---|---|---:|---:|
| independent_1024 | independent_2048 | all | 0.977 | 0.817 |
| independent_1024 | trajectory_2048 | all | 0.279 | 0.176 |
| independent_1024 | independent_2048_256steps | all | 0.967 | 0.780 |
| independent_2048 | trajectory_2048 | all | 0.269 | 0.172 |
| independent_2048 | independent_2048_256steps | all | 0.980 | 0.843 |
| trajectory_2048 | independent_2048_256steps | all | 0.255 | 0.168 |

## Interpretation guide

- High adjacent rank but low early/late rank indicates smooth, systematic timestep drift; contiguous timestep buckets may help.
- High static-mask overlap means a single score summed across calibration timesteps is adequate.
- Identity CV is computed after removing each timestep's global score scale, so it measures channel reordering rather than gradient magnitude alone.
- Only the MLP intermediate axis is directly structurally coupled by these artifacts (`ff_proj` + `up_proj` outputs and `ff_out` inputs).
