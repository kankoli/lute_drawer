"""Geometric constructions for bowed-string instruments."""
from .viola_damore import (
    BohemianViolaDAmore, GoldenWidthViolaDAmore, BohemianCornerStationValues,
    BohemianCornerStations, GoldenRectangleLowerBout, LowerBoutLayout, NeckShoulder,
    ReturnRadii, UpperBoutLayout, UpperLowerBoutWidthRatio, ViolaDAmoreBase, WaistRadius,
    WaistStation, WaistWidth,
)

__all__ = [
    "BohemianViolaDAmore", "GoldenWidthViolaDAmore", "GoldenRectangleLowerBout",
    "BohemianCornerStationValues", "BohemianCornerStations", "LowerBoutLayout", "NeckShoulder",
    "ReturnRadii", "UpperBoutLayout", "UpperLowerBoutWidthRatio", "ViolaDAmoreBase",
    "WaistRadius", "WaistStation", "WaistWidth",
]
