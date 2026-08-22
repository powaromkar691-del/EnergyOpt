"""Request/response models for the EnergyOpt API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from energyopt.core.tariff import DEFAULT_SLABS, Tariff, ToDSlab


class SlabModel(BaseModel):
    name: str
    start_hour: int = Field(ge=0, le=23)
    end_hour: int = Field(ge=0, le=24)
    rate_per_kwh: float = Field(gt=0)

    def to_slab(self) -> ToDSlab:
        return ToDSlab(
            name=self.name,
            start_hour=self.start_hour,
            end_hour=self.end_hour % 24,
            rate_per_kwh=self.rate_per_kwh,
        )


class TariffModel(BaseModel):
    slabs: list[SlabModel] | None = None
    demand_charge_per_kw: float = Field(default=425.0, ge=0)
    fixed_charge: float = Field(default=0.0, ge=0)
    name: str = "MSEDCL HT-Commercial (illustrative)"

    def to_tariff(self) -> Tariff:
        slabs = (
            tuple(s.to_slab() for s in self.slabs) if self.slabs else DEFAULT_SLABS
        )
        tariff = Tariff(
            slabs=slabs,
            demand_charge_per_kw=self.demand_charge_per_kw,
            fixed_charge=self.fixed_charge,
            name=self.name,
        )
        tariff.validate()
        return tariff


class AnalyzeRequest(BaseModel):
    tariff: TariffModel = Field(default_factory=TariffModel)


class ForecastRequest(BaseModel):
    horizon: int = Field(default=24, ge=1, le=24 * 14)


class AnomalyRequest(BaseModel):
    z_threshold: float = Field(default=3.0, gt=0)
    iqr_multiplier: float = Field(default=1.5, gt=0)


class OptimizeRequest(BaseModel):
    tariff: TariffModel = Field(default_factory=TariffModel)
    allowed_hours: list[int] | None = None
    hourly_flex_capacity_factor: float = Field(default=2.0, gt=0)
    ramp_limit_kw: float | None = Field(default=None, gt=0)
    peak_cap_kw: float | None = Field(default=None, gt=0)
    solver: str = Field(default="auto", pattern="^(auto|pulp|wolfram)$")
    include_anomalies: bool = True


class SimulateRequest(BaseModel):
    tariff: TariffModel = Field(default_factory=TariffModel)
    from_hours: list[int] = Field(min_length=1)
    to_hours: list[int] = Field(min_length=1)
    share: float = Field(default=1.0, ge=0.0, le=1.0)
    tariff_multiplier: float = Field(default=1.0, gt=0)
