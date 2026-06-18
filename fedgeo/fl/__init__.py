"""Federated learning abstractions and methods."""

from .client import FederatedClient
from .server import FederatedServer

__all__ = ["FederatedClient", "FederatedServer"]
