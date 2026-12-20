"""The one place that creates the Cohere client, plus retry for rate limits."""
import time

from .config import settings

RETRIES = 4
WAIT_S = 7.0   # trial keys allow 10 calls/minute, so one call frees up about every 6 seconds


def client():
    import cohere
    if not settings.live:
        raise RuntimeError("COHERE_API_KEY is not set (put it in .env)")
    return cohere.ClientV2(api_key=settings.cohere_api_key)


def _temporary_errors() -> tuple:
    """Failures worth retrying: rate limits, server-side hiccups, and dropped connections.
    Not retried: bad requests, bad keys, unknown models (retrying would fail the same way)."""
    import httpx
    from cohere.errors import (GatewayTimeoutError, InternalServerError, ServiceUnavailableError,
                               TooManyRequestsError)
    return (TooManyRequestsError, InternalServerError, ServiceUnavailableError, GatewayTimeoutError,
            httpx.TransportError)   # e.g. ReadError: "connection forcibly closed" (seen in the first eval run)


def with_retry(call, *args, **kwargs):
    """Call Cohere; on a temporary failure (rate limit, server error, dropped connection) wait and try again."""
    temporary = _temporary_errors()
    for attempt in range(RETRIES + 1):
        try:
            return call(*args, **kwargs)
        except temporary:
            if attempt == RETRIES:
                raise
            time.sleep(WAIT_S * (attempt + 1))   # wait a little longer each time
