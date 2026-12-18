"""
HASHBREAK AI Modules.

AI-assisted cryptographic research tools for reduced-round SHA-256 analysis.
"""

# These modules expose Typer apps via their `app` attribute
# Import submodules to register CLI commands

__all__ = [
    "differential",
    "correlation", 
    "cuda_optimizer",
    "reporter",
    "verifier",
]