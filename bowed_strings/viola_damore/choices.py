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
