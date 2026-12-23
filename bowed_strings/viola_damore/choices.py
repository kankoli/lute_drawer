"""Typed, composable compass choices for viola d’amore constructions."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar


Resolved = TypeVar("Resolved")


class LayoutChoice(ABC, Generic[Resolved]):
    """Base interface for a strategy that resolves construction data."""

    @abstractmethod
    def resolve(self, instrument) -> Resolved:
        """Resolve this choice using the instrument's named construction units."""


class CompassChoice(LayoutChoice[float]):
    """A compass opening expressed as a ratio of M, m, or BD."""

    def __init__(self, ratio: float, unit: str):
        if unit not in ("M", "m", "BD"):
            raise ValueError("Compass unit must be 'M', 'm', or 'BD'")
        self.ratio = ratio
        self.unit = unit

    def resolve(self, instrument) -> float:
        return self.ratio * getattr(instrument, self.unit)


class WaistStation(CompassChoice):
    def __init__(self, ratio=2, unit="m"):
        super().__init__(ratio, unit)


class WaistWidth(CompassChoice):
    def __init__(self, ratio=5/4, unit="M"):
        super().__init__(ratio, unit)


class WaistRadius(CompassChoice):
    def __init__(self, ratio=1, unit="m"):
        super().__init__(ratio, unit)


@dataclass(frozen=True)
class ReturnRadiusValues:
    upper: float
    lower: float


class ReturnRadii(LayoutChoice[ReturnRadiusValues]):
    def __init__(self, upper_ratio=3/10, upper_unit="m",
                 lower_ratio=3/10, lower_unit="M"):
        self.upper = CompassChoice(upper_ratio, upper_unit)
        self.lower = CompassChoice(lower_ratio, lower_unit)

    def resolve(self, instrument) -> ReturnRadiusValues:
        return ReturnRadiusValues(self.upper.resolve(instrument),
                                  self.lower.resolve(instrument))


@dataclass(frozen=True)
class LowerBoutValues:
    full_width: float
    radius: float


class LowerBoutLayout(LayoutChoice[LowerBoutValues]):
    def __init__(self, width_ratio=5/8, width_unit="BD", radius_ratio=1, radius_unit="M"):
        self.width = CompassChoice(width_ratio, width_unit)
        self.radius = CompassChoice(radius_ratio, radius_unit)

    def resolve(self, instrument) -> LowerBoutValues:
        return LowerBoutValues(self.width.resolve(instrument),
                               self.radius.resolve(instrument))


class GoldenRectangleLowerBout(LowerBoutLayout):
    """Lower bout width set by a golden body-length-to-width rectangle."""

    def __init__(self, radius_ratio=1, radius_unit="M"):
        super().__init__(width_ratio=2 / (1 + 5**0.5), width_unit="BD",
                         radius_ratio=radius_ratio, radius_unit=radius_unit)


@dataclass(frozen=True)
class UpperBoutValues:
    station: float
    radius: float
    side_offset: float
    side_radius: float


@dataclass(frozen=True)
class UpperLowerBoutWidthRatio:
    """Fixed upper-to-lower full-width relationship used by the base layout."""

    def upper_half_width(self, lower_full_width: float) -> float:
        return lower_full_width * 4 / 5 / 2


class UpperBoutLayout(LayoutChoice[UpperBoutValues]):
    def __init__(self, station_ratio=1/2, station_unit="M+m",
                 radius_ratio=1, radius_unit="m",
                 side_radius_ratio=3):
        self.station_ratio, self.station_unit = station_ratio, station_unit
        self.radius = CompassChoice(radius_ratio, radius_unit)
        self.side_radius_ratio = side_radius_ratio

    def resolve(self, instrument) -> UpperBoutValues:
        station_basis = (instrument.M + instrument.m
                         if self.station_unit == "M+m"
                         else getattr(instrument, self.station_unit))
        radius = self.radius.resolve(instrument)
        side_radius = self.side_radius_ratio * radius
        if side_radius <= radius:
            raise ValueError("Upper side radius must exceed upper bout radius")
        return UpperBoutValues(
            station=self.station_ratio * station_basis,
            radius=radius,
            side_offset=side_radius - radius,
            side_radius=side_radius,
        )


@dataclass(frozen=True)
class NeckShoulderValues:
    neck_half_width: float
    shoulder_radius: float


class NeckShoulder(LayoutChoice[NeckShoulderValues]):
    def __init__(self, neck_ratio=1/4, neck_unit="M", shoulder_ratio=1/2, shoulder_unit="m"):
        self.neck_half_width = CompassChoice(neck_ratio, neck_unit)
        self.shoulder_radius = CompassChoice(shoulder_ratio, shoulder_unit)

    def resolve(self, instrument) -> NeckShoulderValues:
        return NeckShoulderValues(
            self.neck_half_width.resolve(instrument),
            self.shoulder_radius.resolve(instrument),
        )


@dataclass(frozen=True)
class BohemianCornerStationValues:
    upper: float
    lower: float


class BohemianCornerStations(LayoutChoice[BohemianCornerStationValues]):
    """Corner stations used by the Bohemian viola d’amore layout."""

    def __init__(self, upper_fraction=1/2, lower_offset_ratio=1/4, lower_offset_unit="m"):
        self.upper_fraction = upper_fraction
        self.lower_offset = CompassChoice(lower_offset_ratio, lower_offset_unit)

    def resolve(self, instrument) -> BohemianCornerStationValues:
        waist_station = instrument.waist_station.resolve(instrument)
        upper_station = instrument.upper_station
        return BohemianCornerStationValues(
            upper=upper_station + self.upper_fraction * (waist_station - upper_station),
            lower=instrument.length / 2 + self.lower_offset.resolve(instrument),
        )


class GoldenUpperCornerStations(BohemianCornerStations):
    """Use the first third of the upper-bout-to-waist interval for the upper corner."""

    def __init__(self, lower_offset_ratio=1/4, lower_offset_unit="m"):
        super().__init__(upper_fraction=1/3, lower_offset_ratio=lower_offset_ratio,
                         lower_offset_unit=lower_offset_unit)
