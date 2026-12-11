import torch
from OIRCFuse.factory import build_model


def test_paper_symbols_and_shapes() -> None:
    config = {
        "network": {
            "in_channels": 1,
            "base_channels": 8,
            "num_sources": 2,
            "temporal_block": "gru",
            "residual_scale": 0.2,
            "contribution_refiner": "gru",
            "contribution_normalization": "softmax",
            "use_attenuation": True,
            "attenuation_mode": "dirichlet",
            "use_source_anchored_reconstruction": True,
            "use_range_projection": True,
            "beta_min": 0.02,
            "beta_max": 0.8,
            "proj_eps": 0.05,
        }
    }
    model = build_model(config).eval()
    sources = torch.rand(1, 2, 3, 1, 16, 16)
    with torch.inference_mode():
        output = model(sources)
    assert output["fused"].shape == (1, 3, 1, 16, 16)
    assert output["base"].shape == output["fused"].shape
    assert output["delta"].shape == output["fused"].shape
    assert output["uncertainty"].shape == (1, 1, 3, 1, 16, 16)
    for contribution in output["R"]:
        torch.testing.assert_close(
            contribution.sum(dim=1),
            torch.ones_like(contribution[:, 0]),
            atol=1e-05,
            rtol=1e-05,
        )
