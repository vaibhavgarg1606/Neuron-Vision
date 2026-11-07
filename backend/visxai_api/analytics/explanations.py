"""Deterministic, template-based explanations built from measured values. No models, no generated text.

Each function returns `{"summary": str, "details": [str, ...]}`: a plain-language summary for beginners and technical
details (thresholds, formulas, caveats) for the expandable section. Wording avoids claims about what a channel or
region "detects"; it only reports what was measured.
"""
from typing import Any, Dict, List, Sequence

from .channel_insights import ACTIVE_MIN_FRACTION, ACTIVE_REL_MAX, NEAR_ZERO_REL

CHANNEL_CAVEAT = (
    "A channel number is only its position in the layer. This analysis does not say what a channel detects."
)


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def region_words(row: float, col: float) -> str:
    """Fractions in 0..1 (0,0 = top-left) -> 'upper left', 'centre', ..."""
    v = "upper" if row < 0.34 else "lower" if row > 0.66 else "middle"
    h = "left" if col < 0.34 else "right" if col > 0.66 else "centre"
    return "centre" if v == "middle" and h == "centre" else f"{v} {h}".replace("middle ", "")


def explain_layer(name: str, stats: Dict[str, Any], post_relu: bool = True) -> Dict[str, Any]:
    total, active = stats["channel_count"], stats["active_count"]
    channels = stats["channels"]
    top = max(channels, key=lambda c: c["mean"]) if channels else None
    unit = "channel" if total == 1 else "channels"
    if total == 1:
        summary = (
            f"{name} is one vector of values. "
            f"{_pct(1 - channels[0]['near_zero_fraction'])} of them are clearly above zero for this input."
        )
    else:
        summary = (
            f"{active} of {total} {unit} in {name} ({_pct(stats['active_fraction'])}) responded strongly to this input; "
            f"the rest were weak or silent."
        )
    details: List[str] = [
        f"Layer's largest absolute activation: {stats['layer_abs_max']:.4g}.",
        f"Active channel: max |activation| >= {ACTIVE_REL_MAX:.0%} of that value and at least "
        f"{ACTIVE_MIN_FRACTION:.0%} of its values above the near-zero cutoff.",
        f"Near zero: |activation| <= {NEAR_ZERO_REL:.0%} of the layer maximum. Zero fraction counts exact zeros.",
    ]
    if top is not None and total > 1:
        details.append(f"Highest mean activation: channel {top['channel']} ({top['mean']:.4g}).")
    if not post_relu:
        details.append("Values were captured before the ReLU, so negative values and few exact zeros are expected.")
    details.append(CHANNEL_CAVEAT)
    return {"summary": summary, "details": details}


def explain_progression(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if len(rows) < 2:
        return {"summary": "Only one layer was analysed, so there is no progression to compare.", "details": []}
    first, last = rows[0], rows[-1]
    delta = last["active_fraction"] - first["active_fraction"]
    if delta <= -0.10:
        trend = "falls"
    elif delta >= 0.10:
        trend = "rises"
    else:
        trend = "stays about the same"
    peak = max(rows, key=lambda r: r["active_fraction"])
    summary = (
        f"The share of strongly responding channels {trend} from {_pct(first['active_fraction'])} in {first['name']} "
        f"to {_pct(last['active_fraction'])} in {last['name']}."
    )
    details = [
        f"Highest share: {_pct(peak['active_fraction'])} in {peak['name']}.",
        f"Mean zero fraction: {_pct(first['zero_fraction'])} in {first['name']} and {_pct(last['zero_fraction'])} in {last['name']}.",
        f"Trend is 'rises' or 'falls' when the first and last layers differ by at least 10 percentage points.",
        "Each layer is judged against its own maximum, so layers are compared by how many channels stand out, not by raw size.",
    ]
    return {"summary": summary, "details": details}


def explain_occlusion(label: str, m: Dict[str, Any]) -> Dict[str, Any]:
    if m["peak_drop"] <= 0.01:
        summary = (
            f"Hiding small squares barely changed the probability of '{label}' "
            f"(largest drop {m['peak_drop']:.3f}), so no single region is critical for this prediction."
        )
    else:
        summary = (
            f"Hiding the {m['region']} of the image lowered the probability of '{label}' the most, "
            f"from {_pct(m['baseline_probability'])} to {_pct(max(m['baseline_probability'] - m['peak_drop'], 0))}."
        )
    details = [
        f"Method: a {m['patch']}x{m['patch']} square set to background is slid with stride {m['stride']} "
        f"({m['positions']} positions); the map shows the average probability drop of the squares covering each pixel.",
        f"The most sensitive 10% of pixels hold {_pct(m['concentration'])} of the total positive sensitivity; "
        f"{_pct(m['ink_overlap'])} of them lie on the drawn stroke.",
        "Occlusion shows which input regions this prediction depends on. It does not explain how the network computes it.",
    ]
    return {"summary": summary, "details": details}


def explain_gradcam(label: str, layer_name: str, m: Dict[str, Any]) -> Dict[str, Any]:
    summary = (
        f"For the class '{label}', the strongest evidence in {layer_name} is in the {m['region']} of the image; "
        f"the brightest 10% of the map holds {_pct(m['concentration'])} of the total."
    )
    details = [
        "Method: Grad-CAM weights each channel of the chosen layer by the average gradient of the class score, "
        "sums them, keeps positive values and rescales to 0..1.",
        f"Map resolution before upscaling is that of {layer_name}; deeper layers give coarser maps.",
        "Grad-CAM shows where the chosen layer contributed to the class score. It does not prove the network "
        "recognises an object there.",
    ]
    return {"summary": summary, "details": details}
