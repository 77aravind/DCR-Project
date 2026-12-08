"""Retrieval Gateway package: external knowledge acquisition for DCR."""

from .gateway import RetrievalGateway
from .models import GatewayResult, RetrievedDocument, SourceError, SourceMetadata, SourceUnavailable

__all__ = [
    "RetrievalGateway",
    "GatewayResult",
    "RetrievedDocument",
    "SourceError",
    "SourceMetadata",
    "SourceUnavailable",
]
