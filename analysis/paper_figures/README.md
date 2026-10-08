# Figures for analysis.tex

The three PDF files are vector figures for the paper. Matching PNGs are previews. Regenerate them with:

    python3 ../make_paper_analysis_figures.py

1. **primary_block_stability.pdf** — Main temporal-stability figure. Source: ../../results/layerwise_analysis/block_metrics.csv, primary independent_2048_256steps capture, bottom-50% diagnostic masks. Shows one-mask and four-bucket Jaccard by transformer block. Attach this to the paragraph about blocks 5–9, 15–19, and late-block timestep dependence. Its gain is mask agreement, not measured quality or speed.
2. **cross_run_consensus.pdf** — Cross-capture candidate-screen figure. Source: ../../results/pruning_readiness/summary.json. Shows that independent aggregate masks agree more than timestep-persistent masks, and that the joint consensus screen retains 47.4% or 55.5% of the nominal 20% or 30% budgets. The bars have different denominators, explained in the LaTeX caption.
3. **block17_causal_intervention.pdf** — Causal pilot figure. Source: ../../findings/results/mlp_causal_micro/consensus_block17/aggregate/cross_state_summary.json. Shows mean dense-to-ablated KL and signed target-NLL change from three held-out C4 texts for consensus Fisher, mean Fisher, magnitude, and random 4.997% coupled-channel ablations in block 17. It makes the metric trade-off visible.

The older trajectory figures in ../results/timestep_scores/ visualize a **trajectory-following** capture. They should be used only as diagnostic figures for the gradient-collapse caveat, not as primary evidence for the independent-capture results above. In particular, trajectory_activation_gradient_magnitude.pdf supports the statement that the output-gradient RMS collapses near the high-mask endpoint while input-activation RMS changes much less.

To use the LaTeX section, copy analysis.tex and this paper_figures/ directory beside your paper's main.tex; load graphicx in the preamble, then add \input{analysis.tex}. If your images live elsewhere, define \analysisfigdir to that directory before the \input.
