"""Geometric constructions for bowed-string instruments."""
from .viola_damore import (
    BohemianViolaDAmore, BohemianWideWaist, GoldenWidthViolaDAmore,
    GoldenCornerViolaDAmore,
    LambertViolaDAmore,
    LambertWideWaistViolaDAmore,
    BohemianCornerStationValues, BohemianCornerStations, GoldenRectangleLowerBout,
    GoldenUpperCornerStations, LowerBoutLayout, NeckShoulder,
    ReturnRadii, UpperBoutLayout, UpperLowerBoutWidthRatio, ViolaDAmoreBase, WaistRadius,
    WaistStation, WaistWidth,
)

__all__ = [
    "BohemianViolaDAmore", "BohemianWideWaist", "GoldenWidthViolaDAmore",
    "GoldenCornerViolaDAmore",
    "LambertViolaDAmore",
    "LambertWideWaistViolaDAmore",
    "GoldenRectangleLowerBout", "GoldenUpperCornerStations",
    "BohemianCornerStationValues", "BohemianCornerStations", "LowerBoutLayout", "NeckShoulder",
    "ReturnRadii", "UpperBoutLayout", "UpperLowerBoutWidthRatio", "ViolaDAmoreBase",
    "WaistRadius", "WaistStation", "WaistWidth",
]
