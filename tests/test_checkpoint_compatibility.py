from pathlib import Path
from OIRCFuse.factory import build_model
from OIRCFuse.utils.checkpoint import load_checkpoint, extract_model_state


def test_released_weights():
    path = Path(__file__).resolve().parents[1] / "weights" / "oirc.pth"
    checkpoint = load_checkpoint(path)
    model = build_model(checkpoint["config"])
    model.load_state_dict(
        extract_model_state(checkpoint, use_ema=True), strict=True
    )
    assert len(model.state_dict()) == 188
