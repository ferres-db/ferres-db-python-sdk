"""VectorDB client for Python."""

import asyncio
import time
import json
from typing import List, Optional, Dict, Any
from urllib.parse import urljoin, quote

import httpx
import structlog

from .models import (
    Point,
    Collection,
    CollectionListItem,
    CollectionDetail,
    PointDetail,
    ListPointsResult,
    SearchResult,
    SearchResponse,
    UpsertResult,
    DeletePointsResult,
    DistanceMetric,
    QuantizationConfig,
    TieredStorageConfig,
    TierDistribution,
    ApiKeyInfo,
    CreateKeyResponse,
    EstimateSearchResponse,
    QueryCostEstimate,
    SearchExplanation,
    ReindexJob,
    StartReindexResponse,
    SubgraphResponse,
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

# Configure structlog
logger = structlog.get_logger()


class VectorDBClient:
    """Client for interacting with FerresDB vector database."""
    
    # Maximum batch size for upsert operations
    MAX_BATCH_SIZE = 1000
    
    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout: int = 30,
    ):
        """
        Initialize the VectorDB client.

        Args:
            base_url: Base URL of the FerresDB server (e.g., "http://localhost:8080")
            api_key: Optional API key for authentication (Authorization: Bearer <key>).
                     Required for all data routes (collections, points, keys).
            timeout: Request timeout in seconds (default: 30)
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers=headers,
        )
        self.logger = logger.bind(client="VectorDBClient")
    
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
    
    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()
    
    async def _handle_error(self, response: httpx.Response) -> None:
        """Handle API errors and raise appropriate exceptions."""
        try:
            error_data = await response.json()
            error_type = error_data.get("error", "unknown")
            message = error_data.get("message", "Unknown error")
            code = error_data.get("code", response.status_code)
        except Exception:
            error_type = "unknown"
            message = response.text or f"HTTP {response.status_code}"
            code = response.status_code
        
        error_map = {
            "collection_not_found": CollectionNotFoundError,
            "collection_already_exists": CollectionAlreadyExistsError,
            "invalid_dimension": InvalidDimensionError,
            "invalid_payload": InvalidPayloadError,
            "internal_error": InternalError,
        }
        
        # Handle budget_exceeded specially (includes estimate in body)
        if error_type == "budget_exceeded":
            estimate = error_data.get("estimate", {}) if isinstance(error_data, dict) else {}
            raise BudgetExceededError(message, estimate=estimate)
        
        error_class = error_map.get(error_type, VectorDBError)
        
        if error_class == CollectionNotFoundError:
            # Try to extract collection name from message
            if "collection '" in message:
                collection_name = message.split("collection '")[1].split("'")[0]
                raise CollectionNotFoundError(collection_name)
        
        if error_class == CollectionAlreadyExistsError:
            if "collection '" in message:
                collection_name = message.split("collection '")[1].split("'")[0]
                raise CollectionAlreadyExistsError(collection_name)
        
        raise error_class(message)
    
    async def _request(
        self,
        method: str,
        path: str,
        json_data: Optional[dict] = None,
        max_retries: int = 3,
    ) -> httpx.Response:
        """
        Make an HTTP request with automatic retry and exponential backoff.
        
        Args:
            method: HTTP method (GET, POST, DELETE, etc.)
            path: API path (e.g., "/api/v1/collections")
            json_data: Optional JSON payload
            max_retries: Maximum number of retry attempts
        
        Returns:
            HTTP response
        
        Raises:
            ConnectionError: If connection fails after retries
            VectorDBError: For API errors
        """
        url = urljoin(self.base_url + "/", path.lstrip("/"))
        
        for attempt in range(max_retries + 1):
            try:
                self.logger.debug(
                    "making_request",
                    method=method,
                    url=url,
                    attempt=attempt + 1,
                )
                
                response = await self.client.request(
                    method=method,
                    url=url,
                    json=json_data,
                )
                
                # Success
                if response.is_success:
                    self.logger.debug(
                        "request_success",
                        method=method,
                        url=url,
                        status_code=response.status_code,
                    )
                    return response
                
                # Client errors (4xx) should not be retried
                if 400 <= response.status_code < 500:
                    await self._handle_error(response)
                
                # Server errors (5xx) should be retried
                if response.status_code >= 500:
                    if attempt < max_retries:
                        wait_time = 2 ** attempt  # Exponential backoff
                        self.logger.warning(
                            "server_error_retrying",
                            status_code=response.status_code,
                            attempt=attempt + 1,
                            wait_time=wait_time,
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        await self._handle_error(response)
                
                # Other errors
                await self._handle_error(response)
                
            except httpx.TimeoutException as e:
                if attempt < max_retries:
                    wait_time = 2 ** attempt
                    self.logger.warning(
                        "timeout_retrying",
                        attempt=attempt + 1,
                        wait_time=wait_time,
                    )
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    raise ConnectionError(f"Request timeout after {max_retries + 1} attempts: {e}")
            
            except httpx.RequestError as e:
                if attempt < max_retries:
                    wait_time = 2 ** attempt
                    self.logger.warning(
                        "connection_error_retrying",
                        error=str(e),
                        attempt=attempt + 1,
                        wait_time=wait_time,
                    )
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    raise ConnectionError(f"Connection error after {max_retries + 1} attempts: {e}")
        
        raise ConnectionError(f"Request failed after {max_retries + 1} attempts")
    
    async def create_collection(
        self,
        name: str,
        dimension: int,
        distance: DistanceMetric,
        enable_bm25: Optional[bool] = None,
        bm25_text_field: Optional[str] = None,
        quantization: Optional[QuantizationConfig] = None,
        tiered_storage: Optional[TieredStorageConfig] = None,
        retention_days: Optional[int] = None,
    ) -> Collection:
        """
        Create a new collection.

        Args:
            name: Collection name (alphanumeric, hyphens, underscores only)
            dimension: Vector dimension (1-4096)
            distance: Distance metric to use
            enable_bm25: Optional; enable BM25 index for hybrid search (default: False)
            bm25_text_field: Optional; metadata key used as text for BM25 (default: "text")
            quantization: Optional; quantization config. Use
                ``QuantizationConfig.scalar_int8()`` for SQ8 (with optional QJL
                residual correction via ``enable_qjl=True``), or
                ``QuantizationConfig.polar_quant()`` for PolarQuant.
            tiered_storage: Optional; tiered storage config. When enabled, points are
                automatically moved between Hot (RAM), Warm (mmap), and Cold (disk)
                tiers based on access frequency.
            retention_days: Optional; automatically purge WAL entries older than this
                many days. ``None`` means keep data indefinitely (default).

        Returns:
            Created collection

        Raises:
            CollectionAlreadyExistsError: If collection already exists
            InvalidDimensionError: If dimension is invalid
            InvalidPayloadError: If payload is invalid
        """
        payload: Dict[str, Any] = {
            "name": name,
            "dimension": dimension,
            "distance": distance.value,
        }
        if enable_bm25 is not None:
            payload["enable_bm25"] = enable_bm25
        if bm25_text_field is not None:
            payload["bm25_text_field"] = bm25_text_field
        if quantization is not None:
            payload["quantization"] = quantization.to_dict()
        if tiered_storage is not None:
            payload["tiered_storage"] = tiered_storage.to_dict()
        if retention_days is not None:
            payload["retention_days"] = retention_days

        response = await self._request("POST", "/api/v1/collections", json_data=payload)
        data = await response.json()

        return Collection(
            name=data["name"],
            dimension=data["dimension"],
            distance=DistanceMetric(data["distance"]),
            created_at=data.get("created_at"),
            retention_days=data.get("retention_days"),
        )

    async def patch_collection(
        self,
        name: str,
        retention_days: Optional[int] = None,
    ) -> None:
        """
        Update mutable settings on an existing collection.

        Currently supports updating ``retention_days``.
        Pass ``retention_days=None`` (as an explicit ``null``) to disable retention.

        Args:
            name: Collection name
            retention_days: New retention period in days, or ``None`` to disable.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        payload: Dict[str, Any] = {"retention_days": retention_days}
        await self._request("PATCH", f"/api/v1/collections/{name}", json_data=payload)
    
    async def list_collections(self) -> List[CollectionListItem]:
        """
        List all collections.
        
        Returns:
            List of collections
        """
        response = await self._request("GET", "/api/v1/collections")
        data = await response.json()
        
        return [
            CollectionListItem.from_dict(item)
            for item in data["collections"]
        ]
    
    async def get_collection(self, name: str) -> CollectionDetail:
        """
        Get detailed information about a single collection.

        Args:
            name: Collection name

        Returns:
            CollectionDetail with dimension, num_points, last_updated, distance, and stats.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        response = await self._request("GET", f"/api/v1/collections/{name}")
        data = await response.json()
        return CollectionDetail.from_dict(data)

    async def delete_collection(self, name: str) -> None:
        """
        Delete a collection.
        
        Args:
            name: Collection name
        
        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        await self._request("DELETE", f"/api/v1/collections/{name}")
    
    async def upsert_points(
        self,
        collection: str,
        points: List[Point],
    ) -> UpsertResult:
        """
        Upsert points into a collection.
        
        Automatically batches points if the list exceeds MAX_BATCH_SIZE (1000).
        
        Args:
            collection: Collection name
            points: List of points to upsert
        
        Returns:
            Upsert result with upserted count and failed points
        
        Raises:
            CollectionNotFoundError: If collection doesn't exist
            InvalidDimensionError: If vector dimensions don't match
        """
        if not points:
            return UpsertResult(upserted=0, failed=[])
        
        # Batch points if necessary
        if len(points) <= self.MAX_BATCH_SIZE:
            return await self._upsert_batch(collection, points)
        
        # Split into batches
        total_upserted = 0
        all_failed = []
        
        for i in range(0, len(points), self.MAX_BATCH_SIZE):
            batch = points[i:i + self.MAX_BATCH_SIZE]
            result = await self._upsert_batch(collection, batch)
            total_upserted += result.upserted
            all_failed.extend(result.failed)
        
        return UpsertResult(upserted=total_upserted, failed=all_failed)
    
    async def _upsert_batch(
        self,
        collection: str,
        points: List[Point],
    ) -> UpsertResult:
        """Upsert a single batch of points."""
        payload = {
            "points": [point.to_dict() for point in points],
        }
        
        response = await self._request(
            "POST",
            f"/api/v1/collections/{collection}/points",
            json_data=payload,
        )
        data = await response.json()
        
        return UpsertResult.from_dict(data)
    
    async def delete_points(
        self,
        collection: str,
        ids: List[str],
        namespace: Optional[str] = None,
    ) -> DeletePointsResult:
        """
        Delete points from a collection by IDs.

        Args:
            collection: Collection name
            ids: List of point IDs to delete
            namespace: Optional logical namespace (multitenancy); when given,
                only points in this namespace are deleted for the provided ids.

        Returns:
            DeletePointsResult with the number of points actually deleted.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
            InvalidPayloadError: If ids list is empty
        """
        if not ids:
            raise InvalidPayloadError("ids cannot be empty")

        payload: Dict[str, Any] = {"ids": ids}
        if namespace is not None:
            payload["namespace"] = namespace

        response = await self._request(
            "DELETE",
            f"/api/v1/collections/{collection}/points",
            json_data=payload,
        )
        data = await response.json()
        return DeletePointsResult.from_dict(data)
    
    async def search(
        self,
        collection: str,
        vector: List[float],
        limit: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        budget_ms: Optional[int] = None,
        namespace: Optional[str] = None,
        vector_field: Optional[str] = None,
        rerank: bool = False,
    ) -> SearchResponse:
        """
        Search for similar vectors in a collection.

        Args:
            collection: Collection name
            vector: Query vector
            limit: Maximum number of results (default: 10)
            filter: Optional metadata filter (equality matching)
            budget_ms: Optional latency budget in milliseconds. If the estimated
                cost exceeds this budget, the server returns 422 without executing
                the search. Catch ``BudgetExceededError`` for the detailed estimate.
            namespace: Optional logical namespace (multitenancy) to restrict results.
            vector_field: Optional named vector field to search against (e.g.
                "title_vector", "content_vector"). Omit or "default" for main vector.
            rerank: When ``True``, re-score the top candidates with the
                integrated Cross-Encoder ONNX model. Requires the server to be
                built with the ``rerank`` feature. Response will include
                ``rerank_ms`` timing. Default: False.

        Returns:
            SearchResponse with results, took_ms, optional query_id, and optional rerank_ms.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
            InvalidDimensionError: If vector dimension doesn't match collection
            BudgetExceededError: If budget_ms is set and estimated cost exceeds it
        """
        payload: Dict[str, Any] = {
            "vector": vector,
            "limit": limit,
        }

        if filter is not None:
            payload["filter"] = filter

        if budget_ms is not None:
            payload["budget_ms"] = budget_ms

        if namespace is not None:
            payload["namespace"] = namespace

        if vector_field is not None:
            payload["vector_field"] = vector_field

        if rerank:
            payload["rerank"] = True

        response = await self._request(
            "POST",
            f"/api/v1/collections/{collection}/search",
            json_data=payload,
        )
        data = await response.json()
        
        return SearchResponse.from_dict(data)

    async def list_keys(self) -> List[ApiKeyInfo]:
        """
        List API keys (metadata only; requires valid API key with Editor/Admin role).

        Returns:
            List of API key info (id, name, key_prefix, created_at).
        """
        response = await self._request("GET", "/api/v1/keys")
        data = await response.json()
        return [ApiKeyInfo.from_dict(item) for item in data]

    async def create_key(
        self,
        name: str,
        allowed_namespaces: Optional[List[str]] = None,
    ) -> CreateKeyResponse:
        """
        Create a new API key. The raw key is returned only once; store it securely.

        Args:
            name: Display name for the key (trimmed).
            allowed_namespaces: Optional list of namespaces this key is restricted to.
                When set, the key can only access points in the given namespaces.
                ``None`` (default) means unrestricted access.

        Returns:
            CreateKeyResponse including the raw `key` (only time it is returned).

        Raises:
            InvalidPayloadError: If name is empty after trimming.
        """
        trimmed = name.strip()
        if not trimmed:
            raise InvalidPayloadError("name is required")
        payload: Dict[str, Any] = {"name": trimmed}
        if allowed_namespaces is not None:
            payload["allowed_namespaces"] = allowed_namespaces
        response = await self._request("POST", "/api/v1/keys", json_data=payload)
        data = await response.json()
        return CreateKeyResponse.from_dict(data)

    async def update_key(
        self,
        key_id: int,
        allowed_namespaces: Optional[List[str]],
    ) -> None:
        """
        Update the namespace restrictions on an existing API key.

        Args:
            key_id: Numeric id of the key (from list_keys or create_key).
            allowed_namespaces: New list of allowed namespaces, or ``None`` to
                remove all namespace restrictions (grant unrestricted access).
        """
        await self._request(
            "PUT",
            f"/api/v1/keys/{key_id}",
            json_data={"allowed_namespaces": allowed_namespaces},
        )

    async def delete_key(self, key_id: int) -> None:
        """
        Delete an API key by id.

        Args:
            key_id: Numeric id of the key (from list_keys or create_key).
        """
        await self._request("DELETE", f"/api/v1/keys/{key_id}")

    # ─── Query Cost Estimation ──────────────────────────────────────────────

    async def estimate_search_cost(
        self,
        collection: str,
        limit: int,
        filter: Optional[Dict[str, Any]] = None,
        include_history: bool = False,
        namespace: Optional[str] = None,
    ) -> EstimateSearchResponse:
        """
        Estimate the cost of a search query **before** executing it.

        Returns estimated latency, memory consumption, HNSW nodes visited,
        whether the query is "expensive", and optimisation recommendations.

        Args:
            collection: Collection name
            limit: Number of results that would be requested
            filter: Optional metadata filter (same format as search)
            include_history: If True, include historical latency percentiles
                (p50/p95/p99/avg) in the response.
            namespace: Optional logical namespace to scope the estimate.

        Returns:
            EstimateSearchResponse with cost estimate and optional history.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        payload: Dict[str, Any] = {"limit": limit}
        if filter is not None:
            payload["filter"] = filter
        if include_history:
            payload["include_history"] = True
        if namespace is not None:
            payload["namespace"] = namespace

        response = await self._request(
            "POST",
            f"/api/v1/collections/{collection}/search/estimate",
            json_data=payload,
        )
        data = await response.json()

        return EstimateSearchResponse.from_dict(data)

    # ─── Explain Query ──────────────────────────────────────────────────────

    async def search_explain(
        self,
        collection: str,
        vector: List[float],
        limit: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> SearchExplanation:
        """
        Search with a detailed explanation of each result.

        Returns **why** each result was returned (or filtered): score
        breakdown, per-condition filter evaluation, ranking before/after
        filters, and HNSW index statistics.

        Args:
            collection: Collection name
            vector: Query vector
            limit: Maximum number of results (default: 10)
            filter: Optional metadata filter

        Returns:
            SearchExplanation with full breakdown per result.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
            InvalidDimensionError: If vector dimension doesn't match collection
        """
        payload: Dict[str, Any] = {
            "vector": vector,
            "limit": limit,
        }
        if filter is not None:
            payload["filter"] = filter

        response = await self._request(
            "POST",
            f"/api/v1/collections/{collection}/search/explain",
            json_data=payload,
        )
        data = await response.json()

        return SearchExplanation.from_dict(data)

    # ─── Hybrid Search ─────────────────────────────────────────────────────

    async def hybrid_search(
        self,
        collection: str,
        query_text: str,
        query_vector: List[float],
        limit: int = 10,
        alpha: float = 0.5,
        fusion: Optional[str] = None,
        rrf_k: Optional[int] = None,
        namespace: Optional[str] = None,
    ) -> SearchResponse:
        """
        Perform a hybrid search combining BM25 keyword matching and vector similarity.

        Requires the collection to have been created with ``enable_bm25=True``.

        Args:
            collection: Collection name (must have BM25 enabled)
            query_text: Text query for BM25 keyword matching
            query_vector: Query vector for similarity search
            limit: Maximum number of results (default: 10)
            alpha: Weight for vector search score (0.0-1.0). ``1-alpha`` is used
                for the BM25 keyword score. Default: 0.5. Used with ``fusion="weighted"``.
            fusion: Fusion strategy — ``"weighted"`` (default) or ``"rrf"``
                (Reciprocal Rank Fusion).
            rrf_k: RRF constant k (default: 60). Only used when ``fusion="rrf"``.
                Higher values smooth rank differences.
            namespace: Optional logical namespace (multitenancy) to restrict results.

        Returns:
            SearchResponse with combined results, took_ms, and optional query_id.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
            InvalidDimensionError: If vector dimension doesn't match collection
        """
        payload: Dict[str, Any] = {
            "query_text": query_text,
            "query_vector": query_vector,
            "limit": limit,
            "alpha": alpha,
        }
        if fusion is not None:
            payload["fusion"] = fusion
        if rrf_k is not None:
            payload["rrf_k"] = rrf_k
        if namespace is not None:
            payload["namespace"] = namespace

        response = await self._request(
            "POST",
            f"/api/v1/collections/{collection}/search/hybrid",
            json_data=payload,
        )
        data = await response.json()

        return SearchResponse.from_dict(data)

    # ─── Point Operations ──────────────────────────────────────────────────

    async def get_point(
        self,
        collection: str,
        point_id: str,
        namespace: Optional[str] = None,
    ) -> PointDetail:
        """
        Get a single point by ID, including its vector and metadata.

        Args:
            collection: Collection name
            point_id: Unique point ID
            namespace: When the point was inserted with a namespace, pass it
                here for correct lookup.

        Returns:
            PointDetail with id, vector, metadata, and created_at.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        url = f"/api/v1/collections/{collection}/points/{point_id}"
        if namespace is not None:
            url = f"{url}?namespace={quote(namespace, safe='')}"
        response = await self._request("GET", url)
        data = await response.json()
        return PointDetail.from_dict(data)

    # ─── Tiered Storage ────────────────────────────────────────────────────

    async def get_tier_distribution(
        self,
        collection: str,
    ) -> TierDistribution:
        """
        Get the distribution of points across storage tiers for a collection.

        Returns the count and estimated memory usage for each tier (Hot, Warm, Cold).
        When tiered storage is not enabled, all points are reported as Hot.

        Args:
            collection: Collection name

        Returns:
            TierDistribution with point counts and memory estimates per tier.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        response = await self._request(
            "GET",
            f"/api/v1/collections/{collection}/tiers",
        )
        data = await response.json()
        return TierDistribution.from_dict(data)

    async def list_points(
        self,
        collection: str,
        limit: int = 100,
        offset: int = 0,
        filter: Optional[Dict[str, Any]] = None,
    ) -> ListPointsResult:
        """
        List points in a collection with pagination.

        Args:
            collection: Collection name
            limit: Maximum number of points per page (default: 100, max: 1000)
            offset: Number of points to skip (default: 0)
            filter: Optional metadata filter as a dict (will be JSON-encoded
                as a query parameter)

        Returns:
            ListPointsResult with points, total, limit, offset, has_more.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        params: Dict[str, Any] = {
            "limit": limit,
            "offset": offset,
        }
        if filter is not None:
            params["filter"] = json.dumps(filter)

        query_string = "&".join(f"{k}={v}" for k, v in params.items())
        response = await self._request(
            "GET",
            f"/api/v1/collections/{collection}/points?{query_string}",
        )
        data = await response.json()
        return ListPointsResult.from_dict(data)

    # ─── Reindex ──────────────────────────────────────────────────────────

    async def start_reindex(self, collection: str) -> "StartReindexResponse":
        """
        Start a background reindex job for a collection.

        Rebuilds the ANN index from scratch without blocking searches.
        At most one reindex job can run per collection at a time.

        Args:
            collection: Collection name

        Returns:
            StartReindexResponse with the job_id and initial status.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
            VectorDBError: If a reindex is already running (409 Conflict)
        """
        response = await self._request(
            "POST",
            f"/api/v1/collections/{collection}/reindex",
        )
        data = await response.json()
        return StartReindexResponse.from_dict(data)

    async def get_reindex_job(
        self, collection: str, job_id: str
    ) -> "ReindexJob":
        """
        Get the status of a specific reindex job.

        Args:
            collection: Collection name
            job_id: Reindex job ID

        Returns:
            ReindexJob with current status, progress and statistics.

        Raises:
            CollectionNotFoundError: If collection or job doesn't exist
        """
        response = await self._request(
            "GET",
            f"/api/v1/collections/{collection}/reindex/{job_id}",
        )
        data = await response.json()
        return ReindexJob.from_dict(data)

    async def list_reindex_jobs(self, collection: str) -> List["ReindexJob"]:
        """
        List all reindex jobs for a collection (newest first).

        Args:
            collection: Collection name

        Returns:
            List of ReindexJob instances.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        response = await self._request(
            "GET",
            f"/api/v1/collections/{collection}/reindex",
        )
        data = await response.json()
        return [ReindexJob.from_dict(j) for j in data["jobs"]]

    # ─── Graph ──────────────────────────────────────────────────────────────

    async def link_points(
        self,
        collection: str,
        from_id: str,
        to_id: str,
    ) -> None:
        """
        Create a non-directed relation (graph edge) between two points.

        The edge is persisted in the WAL and reflected in the stored point
        data (``relations`` field). Both points must exist in the collection.

        Args:
            collection: Collection name
            from_id: ID of the source point
            to_id: ID of the target point

        Raises:
            CollectionNotFoundError: If collection doesn't exist
            InvalidPayloadError: If either point ID doesn't exist
        """
        await self._request(
            "POST",
            f"/api/v1/collections/{collection}/points/link",
            json_data={"from": from_id, "to": to_id},
        )

    async def get_subgraph(
        self,
        collection: str,
        center_id: str,
        depth: int = 1,
        seed: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> "SubgraphResponse":
        """
        Retrieve a BFS subgraph rooted at a given point.

        Args:
            collection: Collection name
            center_id: ID of the center (root) point for BFS traversal
            depth: Number of BFS hops from the center (default: 1)
            seed: When provided, seed the BFS traversal for deterministic sampling
            limit: Maximum total number of nodes to return

        Returns:
            SubgraphResponse with ``nodes`` and ``edges`` lists.

        Raises:
            CollectionNotFoundError: If collection doesn't exist
        """
        params: Dict[str, Any] = {"center_id": center_id, "depth": depth}
        if seed is not None:
            params["seed"] = seed
        if limit is not None:
            params["limit"] = limit

        query_string = "&".join(f"{k}={v}" for k, v in params.items())
        response = await self._request(
            "GET",
            f"/api/v1/collections/{collection}/graph/subgraph?{query_string}",
        )
        data = await response.json()
        return SubgraphResponse.from_dict(data)

    # ─── Point-in-Time Recovery (PITR) ──────────────────────────────────────

    async def get_restore_points(self) -> "GetRestorePointsResponse":
        """
        List available restore points (snapshot + WAL timestamps) per collection.

        Returns:
            GetRestorePointsResponse with a list of RestorePoint entries,
            one per collection.

        Raises:
            VectorDBError: If the server returns an error (e.g. not Admin)
        """
        response = await self._request("GET", "/api/v1/admin/restore/points")
        data = await response.json()
        return GetRestorePointsResponse.from_dict(data)

    async def restore_to_timestamp(
        self,
        timestamp: int,
        collection: Optional[str] = None,
    ) -> "RestoreResponse":
        """
        Restore one or all collections to their state at a given Unix timestamp.

        The server loads the latest snapshot taken *before* ``timestamp`` and
        replays the WAL up to but not including entries after that timestamp.

        .. warning::
            This operation restarts the in-memory state of the affected
            collection(s). Confirm before calling in production.

        Args:
            timestamp: Target Unix timestamp in seconds.
            collection: Collection name to restore. When ``None`` (default),
                all collections are restored.

        Returns:
            RestoreResponse with a message and list of restored collection names.

        Raises:
            VectorDBError: If the server returns an error (e.g. not Admin)
        """
        payload: Dict[str, Any] = {"timestamp": timestamp}
        if collection is not None:
            payload["collection"] = collection
        response = await self._request(
            "POST",
            "/api/v1/admin/restore",
            json_data=payload,
        )
        data = await response.json()
        return RestoreResponse.from_dict(data)
