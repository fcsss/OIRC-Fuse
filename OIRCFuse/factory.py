from __future__ import annotations
from typing import Any
from OIRCFuse.models import OIRCFuseNet


def _pick(
    mapping: dict[str, Any], paper_key: str, checkpoint_key: str, default: Any
) -> Any:
    if paper_key in mapping:
        return mapping[paper_key]
    return mapping.get(checkpoint_key, default)


def build_model(config: dict[str, Any]) -> OIRCFuseNet:
    network = config.get("network", config)
    return OIRCFuseNet(
        in_channels=network.get("in_channels", 1),
        base_channels=network.get("base_channels", 48),
        num_sources=network.get("num_sources", 2),
        temporal_block=network.get("temporal_block", "gru"),
        residual_scale=network.get("residual_scale", 0.2),
        reliability_refiner=_pick(
            network, "contribution_refiner", "reliability_refiner", "gru"
        ),
        rel_normalize=_pick(
            network, "contribution_normalization", "rel_normalize", "softmax"
        ),
        use_uncertainty=_pick(network, "use_attenuation", "use_uncertainty", True),
        use_source_faithful_decoder=_pick(
            network,
            "use_source_anchored_reconstruction",
            "use_source_faithful_decoder",
            True,
        ),
        uncertainty_mode=_pick(
            network, "attenuation_mode", "uncertainty_mode", "dirichlet"
        ),
        beta_min=network.get("beta_min", 0.02),
        beta_max=network.get("beta_max", 0.8),
        proj_eps=network.get("proj_eps", 0.05),
        use_range_projection=network.get("use_range_projection", True),
    )
