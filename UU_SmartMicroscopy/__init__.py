"""
UU_SmartMicroscopy: modular Python platform for feedback (smart) microscopy.

Sub-packages are not imported here, so that importing the package does not pull in heavy optional
dependencies (torch, do-mpc, ...). Import what you need explicitly, e.g.
    from UU_SmartMicroscopy.models.demo import demo
    from UU_SmartMicroscopy.configs import globVars as gv
"""

__version__ = "2.0.0"

__all__ = ["configs",
           "Controllers",
           "Interface",
           "microscopeBridge",
           "models",
           "segmentation"]
