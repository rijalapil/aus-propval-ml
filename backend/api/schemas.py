"""Pydantic v2 request schemas for AusPropVal AI (all-Australia property & amenity features)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    address: str | None = Field(default=None, description="Any real Australian street address")
    suburb: str | None = Field(default="Bondi Beach", description="Australian suburb or town name")
    postcode: str | None = Field(default="2026", description="4-digit Australian postcode")
    state: Literal["NSW", "VIC", "QLD", "WA", "SA", "TAS", "ACT", "NT"] | None = Field(default=None)
    lat: float | None = Field(default=None)
    lon: float | None = Field(default=None)

    property_type: Literal["House", "Townhouse", "Apartment"] = "House"
    bedrooms: int = Field(default=3, ge=1, le=8)
    bathrooms: int = Field(default=2, ge=1, le=6)
    car_spaces: int = Field(default=2, ge=0, le=6)
    land_sqm: float = Field(default=480.0, ge=0.0, le=5000.0)
    frontage_m: float | None = Field(default=None, ge=0.0, le=80.0)
    floor_sqm: float = Field(default=190.0, ge=30.0, le=900.0)
    built_year: int | None = Field(default=None, ge=1880, le=2026)
    building_age_yrs: int = Field(default=18, ge=0, le=140)
    has_pool: bool = False
    has_solar: bool = True
    renovated: bool = True

    station_km: float | None = Field(default=None, ge=0.05, le=30.0)
    school_km: float | None = Field(default=None, ge=0.05, le=20.0)
    park_km: float | None = Field(default=None, ge=0.05, le=20.0)
    amenity_km: float | None = Field(default=None, ge=0.05, le=20.0)
    walkability_score: int | None = Field(default=None, ge=10, le=100)
    school_rating: float | None = Field(default=None, ge=1.0, le=10.0)
    rba_cash_rate: float | None = Field(default=None, ge=0.1, le=9.0)
    visual_condition_score: float | None = Field(default=None, ge=20.0, le=100.0)
