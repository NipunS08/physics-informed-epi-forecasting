"""Model layer: compartment builder, registries, parameter spec, backend shim."""

from epiforecast.models.backend import Backend, NumpyBackend, TorchBackend, get_backend
from epiforecast.models.builder import CompartmentModel, build_model
from epiforecast.models.parameters import ParameterSpec
from epiforecast.models.rates import RATE_REGISTRY, RateContext, RateFunction, register_rate
from epiforecast.models.transmission import (
    TRANSMISSION_REGISTRY,
    TransmissionFunction,
    make_transmission,
    register_transmission,
)

__all__ = [
    "RATE_REGISTRY",
    "TRANSMISSION_REGISTRY",
    "Backend",
    "CompartmentModel",
    "NumpyBackend",
    "ParameterSpec",
    "RateContext",
    "RateFunction",
    "TorchBackend",
    "TransmissionFunction",
    "build_model",
    "get_backend",
    "make_transmission",
    "register_rate",
    "register_transmission",
]
