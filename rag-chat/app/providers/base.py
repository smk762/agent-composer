"""Abstract media-generation provider interfaces (BaseProvider, ImageProvider, VideoProvider), capabilities and result types."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


_SIZE_RE = re.compile(r"\s*(\d{1,5})\s*(?:[x×]\s*(\d{1,5}))?\s*", re.IGNORECASE)
_MIN_EDGE, _MAX_EDGE = 64, 4096


def parse_size(size: Optional[str], default: int = 1024) -> tuple[int, int]:
    """``WxH`` (case-insensitive) or ``N`` for a square; empty means ``default`` square.

    Anything else, or a side outside 64-4096, is a LookupError, which the generation
    router answers with a 400 rather than letting ``int()`` raise a 500."""
    if not size or not size.strip():
        return default, default
    m = _SIZE_RE.fullmatch(size)
    if not m:
        raise LookupError(f"size must be WIDTHxHEIGHT, got {size!r}")
    w = int(m.group(1))
    h = int(m.group(2)) if m.group(2) else w
    if not (_MIN_EDGE <= w <= _MAX_EDGE and _MIN_EDGE <= h <= _MAX_EDGE):
        raise LookupError(f"size {size!r} is out of range: each side {_MIN_EDGE}-{_MAX_EDGE}")
    return w, h


def image_type(data: bytes) -> Optional[tuple[str, str]]:
    """(MIME type, extension) of a raster image, from its magic number; None for anything else."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif", "gif"
    if data[4:12] in (b"ftypavif", b"ftypavis"):
        return "image/avif", "avif"
    return None


# ISO base media brands that are video. An allow-list: HEIF stills, M4A/M4B audio, Canon raw and the like share the
# container under brands of their own, so an unlisted one is not taken for MP4.
_MP4_BRANDS = frozenset((b"isom", b"iso2", b"iso3", b"iso4", b"iso5", b"iso6", b"iso7", b"iso8", b"iso9",
                         b"mp41", b"mp42", b"avc1", b"av01", b"dash", b"mmp4", b"MSNV", b"M4V ", b"M4VH", b"M4VP"))


def video_type(data: bytes) -> Optional[tuple[str, str]]:
    """(MIME type, extension) of a video (or animated GIF), from its magic number; None for anything else."""
    if data[4:8] == b"ftyp":  # ISO base media: the brand says whether it is QuickTime, MP4 or something else
        brand = data[8:12]
        if brand == b"qt  ":
            return "video/quicktime", "mov"
        if brand in _MP4_BRANDS or brand[:3] in (b"3gp", b"3g2"):
            return "video/mp4", "mp4"
        return None
    if data.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in data[:64]:  # EBML; plain Matroska doesn't play
        return "video/webm", "webm"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif", "gif"
    return None


class Capability(str, Enum):
    TEXT_CHAT = "text_chat"
    TEXT_EMBEDDING = "text_embedding"
    IMAGE_GENERATE = "image_generate"
    IMAGE_EDIT = "image_edit"
    IMAGE_INPAINT = "image_inpaint"
    VIDEO_GENERATE = "video_generate"


@dataclass
class GeneratedMedia:
    """A single piece of generated media returned by a provider."""
    data: bytes
    mime_type: str
    filename: str
    width: Optional[int] = None
    height: Optional[int] = None
    duration_seconds: Optional[float] = None


@dataclass
class GenerationResult:
    """Result from a provider generation call."""
    media: List[GeneratedMedia] = field(default_factory=list)
    model: str = ""
    provider: str = ""
    raw_response: Optional[dict] = None


class BaseProvider(ABC):
    """Abstract base for all AI providers."""

    name: str = ""
    capabilities: List[Capability] = []

    @abstractmethod
    async def validate_config(self) -> bool:
        """Return True if the provider's configuration (API key, URL, etc.) is valid."""
        ...

    def supports(self, capability: Capability) -> bool:
        return capability in self.capabilities

    def available_models(self, capability: Capability) -> List[str]:
        """Return the model identifiers this provider offers for a given capability."""
        return []


class ImageProvider(BaseProvider):
    """Provider that can generate and optionally edit images."""

    @abstractmethod
    async def generate_image(
        self,
        prompt: str,
        *,
        negative_prompt: Optional[str] = None,
        model: Optional[str] = None,
        size: str = "1024x1024",
        n: int = 1,
        style: Optional[str] = None,
    ) -> GenerationResult:
        ...

    async def edit_image(
        self,
        prompt: str,
        image: bytes,
        *,
        mask: Optional[bytes] = None,
        model: Optional[str] = None,
        size: Optional[str] = None,
    ) -> GenerationResult:
        raise NotImplementedError(f"{self.name} does not support image editing")


class VideoProvider(BaseProvider):
    """Provider that can generate video."""

    @abstractmethod
    async def generate_video(
        self,
        prompt: str,
        *,
        image: Optional[bytes] = None,
        model: Optional[str] = None,
        duration: Optional[float] = None,
        aspect_ratio: Optional[str] = None,
    ) -> GenerationResult:
        ...
