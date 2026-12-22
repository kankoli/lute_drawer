"""Bohemian viola d’amore construction from Coates, Figs. 74–75."""

from .base import ViolaDAmoreBase
from .choices import ReturnRadii, WaistRadius, WaistStation, WaistWidth


class BohemianViolaDAmore(ViolaDAmoreBase):
    """Bohemian layout with class-level, replaceable compass choices."""

    instrument_name = "bohemian"
    waist_station = WaistStation(ratio=2, unit="m")
    waist_width = WaistWidth(ratio=5/4, unit="M")
    waist_radius = WaistRadius(ratio=1, unit="m")
    return_radii = ReturnRadii(upper_ratio=3/10, upper_unit="m",
                               lower_ratio=3/10, lower_unit="M")

    def build(self):
        return self._construct_outline(
            self.waist_station, self.waist_width,
            self.waist_radius, self.return_radii,
        )

