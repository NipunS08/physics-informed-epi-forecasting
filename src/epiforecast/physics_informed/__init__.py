"""Step 5 physics-informed models: the neural ODE with beta = NN(inputs) (main model) and a PINN
(reference). torch and torchdiffeq come with the ``torch`` extra and are imported lazily."""

from epiforecast.physics_informed.spec import ODESpec, ode_spec

__all__ = ["ODESpec", "ode_spec"]
