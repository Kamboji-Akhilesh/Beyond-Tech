"""Request/response models for the HTTP API."""

from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, Field


class CreateProcurementRequest(BaseModel):
    material: str = Field(default="Cotton", max_length=120)
    grade: str | None = Field(default=None, max_length=120)
    quantity_tonnes: float = Field(gt=0, description="Quantity required, in tonnes.")
    currency: str = Field(default="USD", min_length=3, max_length=8)
    target_price_per_tonne: float | None = Field(
        default=None, gt=0, description="Internal target; never disclosed to suppliers."
    )
    required_by: dt.datetime | None = None
    delivery_location: str = Field(default="", max_length=200)
    notes: str | None = Field(default=None, max_length=2000)
    requester: str = Field(default="Production Manager", max_length=200)
    allow_split_award: bool = Field(
        default=True,
        description="Allow the quantity to be split across suppliers when none can cover it alone.",
    )


class CancelProcurementRequest(BaseModel):
    reason: str = Field(default="Cancelled by the requester", max_length=500)


class ProcurementSummary(BaseModel):
    id: int
    reference: str
    state: str
    material: str
    grade: str | None
    quantity_tonnes: float
    currency: str
    suppliers_contacted: int
    created_at: dt.datetime
    completed_at: dt.datetime | None


class SupplierResponse(BaseModel):
    id: int
    code: str
    name: str
    contact_email: str
    contact_name: str | None
    cotton_grades: list[str]
    historical_performance: float
    moq_tonnes: float
    payment_terms: str
    lead_time_days: int
    location: str
    active: bool


class GenericResponse(BaseModel):
    detail: str
    data: dict[str, Any] | None = None
