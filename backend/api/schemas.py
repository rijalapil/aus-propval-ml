"""Pydantic v2 request and response schemas for AusPropVal AI."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    address: str | None = Field(default=None, description="Full Australian street address")
    suburb: str | None = Field(default="Bondi Beach", description="Australian suburb name")
    postcode: str | None = Field(default="2026", description="4-digit Australian postcode")
    state: Literal["NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT"] | None = Field(default="NSW")
    lat: float | None = Field(default=None)
    lon: float | None = Field(default=None)

    property_type: Literal["House", "Townhouse", "Apartment"] = "House"
    bedrooms: int = Field(default=3, ge=1, le=8)
    bathrooms: int = Field(default=2, ge=1, le=6)
    car_spaces: int = Field(default=2, ge=0, le=6)
    land_sqm: float = Field(default=480.0, ge=0.0, le=5000.0)
    floor_sqm: float = Field(default=190.0, ge=30.0, le=900.0)
    building_age_yrs: int = Field(default=20, ge=0, le=140)
    has_pool: bool = False
    has_solar: bool = True
    renovated: bool = True

    station_km: float | None = Field(default=None, ge=0.1, le=30.0)
    school_rating: float | None = Field(default=None, ge=1.0, le=10.0)
    rba_cash_rate: float | None = Field(default=None, ge=0.1, le=9.0)
    visual_condition_score: float | None = Field(default=None, ge=20.0, le=100.0)
