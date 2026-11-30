"""Pure-Python stand-in for the uuid-utils package (its compiled DLL is blocked by
Windows Smart App Control). Only what langchain-core / langsmith use: uuid7 + std uuid."""
import os
import time
from uuid import *  # noqa: F401,F403  (UUID, uuid4, NAMESPACE_DNS...)
from uuid import UUID

__version__ = "0.0-shim"


def uuid7(timestamp=None, nanos=None) -> UUID:
    """RFC 9562 UUID version 7: 48-bit Unix time in ms + random bits."""
    ms = int(time.time() * 1000) if timestamp is None else int(timestamp) * 1000 + int((nanos or 0) // 1_000_000)
    rand = int.from_bytes(os.urandom(10), "big")
    value = (ms & ((1 << 48) - 1)) << 80
    value |= 0x7 << 76                                   # version 7
    value |= ((rand >> 62) & 0xFFF) << 64                # 12 random bits
    value |= 0b10 << 62                                  # RFC 4122 variant
    value |= rand & ((1 << 62) - 1)                      # 62 random bits
    return UUID(int=value)