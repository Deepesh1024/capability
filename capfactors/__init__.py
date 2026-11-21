"""capfactors: measuring what individual MoE experts (or dense MLP neuron groups) do.

Three factors, each fixing a known weakness of the original CARE capability vector:

1. Correct input   - units are fed the normalized state they actually receive
                     inside the model (the input to `layer.mlp`), not the raw
                     residual stream.
2. Output direction - per-axis mean output *vector*, not only its norm.
3. Ablation damage  - per-axis KL / cross-entropy change when the unit is
                     removed from the model (a causal definition).

Plus a routing-weighted variant of (2) for MoE models, and a validation step
that tests each factor against merge damage after controlling for usage.
"""

__version__ = "0.1.0"
