"""VectorDB Python SDK."""

from .client import VectorDBClient
from .realtime import RealtimeClient
from .models import (
    Point,
    Collection,
    CollectionListItem,
    CollectionDetail,
    CollectionStats,
    PointDetail,
    ListPointsResult,
    SearchResult,
    SearchResponse,
    UpsertResult,
    DeletePointsResult,
    DistanceMetric,
    # Quantization
    ScalarType,
    ScalarQuantizationConfig,
    PolarQuantizationConfig,
    QuantizationConfig,
    # Tiered Storage
    TieredStorageConfig,
    TierDistribution,
    # API keys
    ApiKeyInfo,
    CreateKeyResponse,
    # Cost estimation
    CostBreakdown,
    QueryCostEstimate,
    HistoricalLatency,
    EstimateSearchResponse,
    # Explain query
    ConditionResult,
    FilterExplanation,
    ExplainResult,
    IndexStats,
    SearchExplanation,
    # Reindex
    ReindexStatus,
    ReindexStats,
    ReindexJob,
    StartReindexResponse,
    # WebSocket messages
    WsAckMessage,
    WsEventMessage,
    WsErrorMessage,
    # Graph
    GraphNode,
    GraphEdge,
    SubgraphResponse,
    # PITR
    RestorePoint,
    GetRestorePointsResponse,
    RestoreResponse,
)
from .exceptions import (
    VectorDBError,
    CollectionNotFoundError,
    CollectionAlreadyExistsError,
    InvalidDimensionError,
    InvalidPayloadError,
    InternalError,
    BudgetExceededError,
    ConnectionError,
)

__all__ = [
    # Clients
    "VectorDBClient",
    "RealtimeClient",
    # Models
    "Point",
    "Collection",
    "CollectionListItem",
    "CollectionDetail",
    "CollectionStats",
    "PointDetail",
    "ListPointsResult",
    "SearchResult",
    "SearchResponse",
    "UpsertResult",
    "DeletePointsResult",
    "DistanceMetric",
    # Quantization
    "ScalarType",
    "ScalarQuantizationConfig",
    "PolarQuantizationConfig",
    "QuantizationConfig",
    # Tiered Storage
    "TieredStorageConfig",
    "TierDistribution",
    # API keys
    "ApiKeyInfo",
    "CreateKeyResponse",
    # Cost estimation
    "CostBreakdown",
    "QueryCostEstimate",
    "HistoricalLatency",
    "EstimateSearchResponse",
    # Explain query
    "ConditionResult",
    "FilterExplanation",
    "ExplainResult",
    "IndexStats",
    "SearchExplanation",
    # Reindex
    "ReindexStatus",
    "ReindexStats",
    "ReindexJob",
    "StartReindexResponse",
    # WebSocket messages
    "WsAckMessage",
    "WsEventMessage",
    "WsErrorMessage",
    # Graph
    "GraphNode",
    "GraphEdge",
    "SubgraphResponse",
    # PITR
    "RestorePoint",
    "GetRestorePointsResponse",
    "RestoreResponse",
    # Exceptions
    "VectorDBError",
    "CollectionNotFoundError",
    "CollectionAlreadyExistsError",
    "InvalidDimensionError",
    "InvalidPayloadError",
    "InternalError",
    "BudgetExceededError",
    "ConnectionError",
]

__version__ = "0.4.0"
