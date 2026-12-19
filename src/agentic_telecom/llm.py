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


def with_retry(call, *args, **kwargs):
    """Call Cohere; if it says 'too many requests' (HTTP 429), wait and try again instead of failing."""
    from cohere.errors import TooManyRequestsError
    for attempt in range(RETRIES + 1):
        try:
            return call(*args, **kwargs)
        except TooManyRequestsError:
            if attempt == RETRIES:
                raise
            time.sleep(WAIT_S * (attempt + 1))   # wait a little longer each time
