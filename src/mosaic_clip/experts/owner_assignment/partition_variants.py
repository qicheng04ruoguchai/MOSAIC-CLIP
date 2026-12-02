"""Owner-partition definitions used by the released mainline and paper controls."""

PARTITION_VARIANTS = {
    "P0_external_balanced": {"external": True, "affinity": "crossmodal", "lambda": None},
    "P2_crossmodal_route_only": {"external": False, "affinity": "crossmodal", "lambda": 1.0},
    "P5_joint_lambda050": {"external": False, "affinity": "crossmodal", "lambda": 0.50},
}

def variant_definition(name: str):
    if name not in PARTITION_VARIANTS:
        raise ValueError(f"unknown released partition variant {name}")
    return dict(PARTITION_VARIANTS[name])
