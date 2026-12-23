"""Viola d’amore constructions with configurable compass and proportion choices."""

from .base import ViolaDAmoreBase
from .choices import (BohemianCornerStations, GoldenRectangleLowerBout,
                      GoldenUpperCornerStations, LowerBoutLayout,
                      NeckShoulder, ReturnRadii,
                      UpperBoutLayout, WaistRadius, WaistStation, WaistWidth)


class BohemianViolaDAmore(ViolaDAmoreBase):
    """Bohemian layout with class-level, replaceable compass choices."""

    instrument_name = "bohemian"
    waist_station = WaistStation(ratio=2, unit="m")
    waist_width = WaistWidth(ratio=5/4, unit="M")
    waist_radius = WaistRadius(ratio=1, unit="m")
    return_radii = ReturnRadii(upper_ratio=3/10, upper_unit="m",
                               lower_ratio=3/10, lower_unit="M")
    lower_bout = LowerBoutLayout(width_ratio=5/8, width_unit="BD",
                                 radius_ratio=1, radius_unit="M")
    upper_bout = UpperBoutLayout(station_ratio=1/2, station_unit="M+m",
                                 radius_ratio=1, radius_unit="m")
    neck_shoulder = NeckShoulder(neck_ratio=1/4, neck_unit="M",
                                 shoulder_ratio=1/2, shoulder_unit="m")
    corner_stations = BohemianCornerStations(upper_fraction=1/2,
                                     lower_offset_ratio=1/4, lower_offset_unit="m")

    def build(self):
        return self._construct_outline(
            self.waist_station, self.waist_width,
            self.waist_radius, self.return_radii,
        )


class BohemianWideWaist(BohemianViolaDAmore):
    """Bohemian layout with a wider waist and adjusted return radii."""

    instrument_name = "bohemian_wide_waist"
    waist_station = WaistStation(21 / 10, "m")
    waist_width = WaistWidth(13 / 10, "M")
    return_radii = ReturnRadii(1 / 4, "m", 1 / 3, "M")



class GoldenWidthViolaDAmore(BohemianViolaDAmore):
    """Bohemian layout with a golden body-length-to-lower-width ratio."""

    instrument_name = "golden_width"
    lower_bout = GoldenRectangleLowerBout(radius_ratio=1, radius_unit="M")


class GoldenCornerViolaDAmore(GoldenWidthViolaDAmore):
    """Golden-width layout with the upper corner one third toward the waist."""

    instrument_name = "golden_corner"
    corner_stations = GoldenUpperCornerStations()


class LambertViolaDAmore(GoldenWidthViolaDAmore):
    """WIP: Jean-Nicolas Lambert layout with a neck shoulder radius of two thirds m."""

    instrument_name = "lambert"
    neck_shoulder = NeckShoulder(neck_ratio=1/4, neck_unit="M",
                                 shoulder_ratio=4/5, shoulder_unit="m")
    upper_bout = UpperBoutLayout(station_ratio=1/2, station_unit="M+m",
                                 radius_ratio=3/4, radius_unit="m")

class LambertWideWaistViolaDAmore(LambertViolaDAmore, BohemianWideWaist):
    instrument_name = "lambert_side_waist"