"""Architecture description derived from the real PyTorch modules.

The model is instantiated on the `meta` device (no weights, no memory) and run once on a zero input of the right
shape; forward hooks record each node's output shape. Nothing here is hand-written per model except the grouping rule.
"""
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
from torch import nn

from .layers import LayerInfo

_FOLDED = (nn.ReLU, nn.Dropout, nn.Identity, nn.Flatten)

GroupFn = Callable[[str, nn.Module, int], str]


def group_by_pool(prefix: str, tail: str = "Classifier") -> GroupFn:
    """Start a new group after every pooling layer; parameterised layers after the last pool go to `tail`."""
    state = {"pools": 0, "tail": False}

    def fn(path: str, module: nn.Module, index: int) -> str:
        if index == 0:
            state.update(pools=0, tail=False)
        if isinstance(module, (nn.Linear, nn.AdaptiveAvgPool2d)):
            state["tail"] = True
        if state["tail"]:
            return tail
        group = f"{prefix} {state['pools'] + 1}"
        if isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
            state["pools"] += 1
        return group

    return fn


def _node_params(module: nn.Module) -> Dict[str, Any]:
    if isinstance(module, nn.Conv2d):
        return {"kernel": list(module.kernel_size), "stride": list(module.stride), "padding": list(module.padding)}
    if isinstance(module, (nn.MaxPool2d, nn.AvgPool2d)):
        k = module.kernel_size
        return {"kernel": [k, k] if isinstance(k, int) else list(k)}
    if isinstance(module, nn.Linear):
        return {"in_features": module.in_features, "out_features": module.out_features}
    return {}


def describe_architecture(
    model: nn.Module,
    name: str,
    input_shape: Sequence[int],
    layers: Sequence[LayerInfo],
    group_fn: GroupFn,
    node_paths: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return `{model, input_shape, groups: [{name, nodes: [...]}]}`.

    `model` must already live on the meta device. Leaf modules are used unless `node_paths` lists the modules to show
    (needed for models like ResNet whose leaves are internal details). ReLU/Dropout nodes are folded into the
    preceding node as `activation`. A node is `inspectable` when an analysis layer captures it (directly, or through
    its folded ReLU), and then carries that layer's `layer_id`.
    """
    model.eval()
    modules = dict(model.named_modules())
    paths = list(node_paths) if node_paths else [n for n, m in modules.items() if n and not list(m.children())]
    shapes: Dict[str, List[int]] = {}
    hooks = [
        modules[p].register_forward_hook(lambda m, i, o, p=p: shapes.__setitem__(p, list(o.shape[1:])))
        for p in paths
    ]
    try:
        with torch.no_grad():
            model(torch.zeros(1, *input_shape, device="meta"))
    finally:
        for h in hooks:
            h.remove()

    by_path = {layer.module_path: layer for layer in layers}
    nodes: List[Dict[str, Any]] = []
    for path in paths:
        module = modules[path]
        if isinstance(module, _FOLDED):
            if nodes and isinstance(module, nn.ReLU):
                nodes[-1]["activation"] = "ReLU"
                nodes[-1]["_act_path"] = path
            continue
        shape = shapes.get(path, [])
        nodes.append({
            "name": path,
            "module_path": path,
            "type": type(module).__name__,
            "output_shape": shape,
            "channels": shape[0] if shape else None,
            "params": sum(p.numel() for p in module.parameters()),
            "details": _node_params(module),
            "activation": None,
            "layer_id": None,
            "inspectable": False,
        })

    groups: List[Dict[str, Any]] = []
    for index, node in enumerate(nodes):
        group_name = group_fn(node["module_path"], modules[node["module_path"]], index)
        layer = by_path.get(node["module_path"]) or by_path.get(node.pop("_act_path", None))
        node.pop("_act_path", None)
        if layer is not None:
            node.update(layer_id=layer.layer_id, name=layer.label, inspectable=True)
        if not groups or groups[-1]["name"] != group_name:
            groups.append({"name": group_name, "nodes": []})
        groups[-1]["nodes"].append(node)

    return {"model": name, "input_shape": list(input_shape), "groups": groups}
