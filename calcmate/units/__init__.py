"""Unit handling: conversion (phases 1b, 7b) and verification (phases 5c, 7)."""

from calcmate.units.conversion import convert, parse_requested_unit, to_si
from calcmate.units.registry import get_registry, to_pint
from calcmate.units.validation import UnitValidator
from calcmate.units.verification import DimensionalVerifier, DimensionCheck, VerificationReport

__all__ = [
    "DimensionCheck",
    "DimensionalVerifier",
    "UnitValidator",
    "VerificationReport",
    "convert",
    "get_registry",
    "parse_requested_unit",
    "to_pint",
    "to_si",
]
