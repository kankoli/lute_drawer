"""Compass-choice strategies whose openings are measured from M and m."""


class CompassChoice:
    def __init__(self, ratio, unit):
        if unit not in ("M", "m"):
            raise ValueError("Compass unit must be 'M' or 'm'")
        self.ratio = ratio
        self.unit = unit

    def value(self, instrument):
        return self.ratio * getattr(instrument, self.unit)


class WaistStation(CompassChoice):
    """Distance from B to the waist station."""
    def __init__(self, ratio=2, unit="m"):
        super().__init__(ratio, unit)


class WaistWidth(CompassChoice):
    """Full waist width."""
    def __init__(self, ratio=5/4, unit="M"):
        super().__init__(ratio, unit)


class WaistRadius(CompassChoice):
    """Radius of the main waist circle."""
    def __init__(self, ratio=1, unit="m"):
        super().__init__(ratio, unit)


class ReturnRadii:
    """Independent compass choices for the upper and lower corner returns."""
    def __init__(self, upper_ratio=3/10, upper_unit="m",
                 lower_ratio=3/10, lower_unit="M"):
        self.upper = CompassChoice(upper_ratio, upper_unit)
        self.lower = CompassChoice(lower_ratio, lower_unit)

    def values(self, instrument):
        return self.upper.value(instrument), self.lower.value(instrument)


class LowerBoutLayout:
    """Full lower-bout width and main arc radius."""
    def __init__(self, width_ratio=5/8, width_unit="BD", radius_ratio=1, radius_unit="M"):
        self.width_ratio, self.width_unit = width_ratio, width_unit
        self.radius_ratio, self.radius_unit = radius_ratio, radius_unit

    def values(self, instrument):
        return (self.width_ratio * getattr(instrument, self.width_unit),
                self.radius_ratio * getattr(instrument, self.radius_unit))


class UpperBoutLayout:
    """Upper widest station, half-width, main radius, and side-arc placement."""
    def __init__(self, station_ratio=1/2, station_unit="M",
                 half_width_ratio=5/4, half_width_unit="m",
                 radius_ratio=1, radius_unit="m",
                 side_offset_ratio=2, side_radius_ratio=3):
        self.station_ratio, self.station_unit = station_ratio, station_unit
        self.half_width_ratio, self.half_width_unit = half_width_ratio, half_width_unit
        self.radius_ratio, self.radius_unit = radius_ratio, radius_unit
        self.side_offset_ratio, self.side_radius_ratio = side_offset_ratio, side_radius_ratio

    def values(self, instrument):
        station_basis = (instrument.M + instrument.m
                         if self.station_unit == "M+m"
                         else getattr(instrument, self.station_unit))
        return (
            self.station_ratio * station_basis,
            self.half_width_ratio * getattr(instrument, self.half_width_unit),
            self.radius_ratio * getattr(instrument, self.radius_unit),
            self.side_offset_ratio * self.radius_ratio * getattr(instrument, self.radius_unit),
            self.side_radius_ratio * self.radius_ratio * getattr(instrument, self.radius_unit),
        )


class NeckShoulder:
    """Neck half-width and shoulder return radius."""
    def __init__(self, neck_ratio=1/4, neck_unit="M", shoulder_ratio=1/2, shoulder_unit="m"):
        self.neck_ratio, self.neck_unit = neck_ratio, neck_unit
        self.shoulder_ratio, self.shoulder_unit = shoulder_ratio, shoulder_unit

    def values(self, instrument):
        return (self.neck_ratio * getattr(instrument, self.neck_unit),
                self.shoulder_ratio * getattr(instrument, self.shoulder_unit))


class CornerStations:
    """Upper corner interpolation and lower corner offset from the bridge."""
    def __init__(self, upper_fraction=1/2, lower_offset_ratio=1/4, lower_offset_unit="m"):
        self.upper_fraction = upper_fraction
        self.lower_offset_ratio, self.lower_offset_unit = lower_offset_ratio, lower_offset_unit

    def upper(self, upper_station, waist_station):
        return upper_station + self.upper_fraction * (waist_station - upper_station)

    def lower(self, instrument):
        return instrument.length / 2 + self.lower_offset_ratio * getattr(instrument, self.lower_offset_unit)
