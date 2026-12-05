"""
Pydantic Schemas matching fal.ai's MiniMax H3 & H3 Max API specification.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from openfal.config import ReferenceImageShortEdge, validate_reference_image_short_edge


class ResolutionEnum(str, Enum):
    R_480P = "480P"
    R_768P = "768P"
    R_1080P = "1080P"
    R_2K = "2K"
    R_4K = "4K"


class AspectRatioEnum(str, Enum):
    ADAPTIVE = "adaptive"
    AR_21_9 = "21:9"
    AR_16_9 = "16:9"
    AR_4_3 = "4:3"
    AR_1_1 = "1:1"
    AR_3_4 = "3:4"
    AR_9_16 = "9:16"


class PromptExpansionMode(str, Enum):
    BALANCED = "balanced"
    FAST = "fast"
    QUALITY = "quality"
    NONE = "none"


class MiniMaxH3Input(BaseModel):
    prompt: str = Field(
        default="Cinematic drone shot rolling over a misty mountain ridge at dawn, sweeping motion, wind howling.",
        description="Text prompt describing the shot, action, visual style, and stereo soundscape cues.",
    )
    duration: float = Field(default=5.0, ge=1.0, le=15.0, description="Video length in seconds (1 to 15s; Animate is capped to the driving clip).")
    resolution: ResolutionEnum = Field(default=ResolutionEnum.R_768P)
    aspect_ratio: AspectRatioEnum = Field(default=AspectRatioEnum.AR_16_9)
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility.")
    fps: int = Field(default=16, ge=8, le=60)
    num_inference_steps: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Denoising steps (defaults: Qwen Turbo 8, Wan MoE 40, Wan Animate 20, MiniMax video 30; MiniMax Image uses its 6-step PDD schedule).",
    )
    guidance_scale: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=20.0,
        description="CFG guidance (Qwen/MiniMax 1; Wan T2V 4 with low-noise 3; Wan I2V 3.5).",
    )
    prompt_expansion_mode: PromptExpansionMode = Field(default=PromptExpansionMode.BALANCED)
    enable_safety_checker: bool = Field(default=True)
    enable_audio: bool = Field(default=True, description="Synthesize synchronized native stereo audio.")
    sync_mode: bool = Field(default=False, description="Return inline base64 data URI instead of local URL.")
    num_images: int = Field(default=1, ge=1, le=4, description="Number of images for H3-Image endpoints.")

    # Multimodal & Reference Conditioning (I2V, Reference-to-Video, Video Face Swap / Recast)
    start_image_url: Optional[str] = Field(default=None, description="Opening frame URL or data URI for I2V.")
    end_image_url: Optional[str] = Field(default=None, description="Optional closing frame URL for FL2VA.")
    image_url: Optional[str] = Field(default=None, description="Alias for start_image_url or edit input image.")
    face_image_url: Optional[str] = Field(
        default=None,
        description="Reference face/identity image URL or data URI for video/image face swap (recast).",
    )
    source_face_url: Optional[str] = Field(default=None, description="Alias for face_image_url.")
    target_video_url: Optional[str] = Field(
        default=None,
        description="Target video URL for minimax/h3-max/recast (video face swap) or relight.",
    )
    video_url: Optional[str] = Field(default=None, description="Alias for target_video_url.")
    driving_video_url: Optional[str] = Field(default=None, description="Driving motion clip for Wan Animate; video_url and target_video_url are aliases.")
    animate_mode: Optional[Literal["animate", "replace"]] = Field(default=None, description="Wan Animate mode; /animate defaults to animate and /recast to replace.")
    segment_frame_length: Literal[77] = Field(default=77, description="Wan Animate uses its native 77-frame context window; duration controls output length independently.")
    prev_segment_conditioning_frames: Literal[1, 5] = Field(default=1, description="Wan Animate overlap between segments.")
    motion_encode_batch_size: int = Field(default=1, ge=1, le=16, description="Face motion encoder batch size; one minimizes memory use.")
    reference_image_urls: List[str] = Field(
        default_factory=list,
        description="Up to 9 reference images for subject/face consistency and omni-reference conditioning.",
    )
    reference_image_short_edge: Optional[ReferenceImageShortEdge] = Field(
        default=None, description="Short edge in pixels for Ref2VA still references. Defaults to 2048 on those routes.",
    )
    reference_video_urls: List[str] = Field(
        default_factory=list,
        description="Up to 3 reference video clips for camera/motion transfer.",
    )
    reference_audio_urls: List[str] = Field(
        default_factory=list,
        description="Up to 3 reference audio clips for voice/timbre matching.",
    )

    model_config = {"extra": "allow"}

    @field_validator("reference_image_short_edge", mode="before")
    @classmethod
    def check_reference_image_short_edge(cls, value: Any, info: ValidationInfo) -> Any:
        validate_reference_image_short_edge(value, (info.context or {}).get("partition", "Ref2VA"))
        return value


class MiniMaxMusic3Input(BaseModel):
    """Input contract for the standalone `minimax_music3` text-to-music component (MiniMax Music 3)."""

    prompt: str = Field(
        ...,
        description=(
            "Music description: genre, subgenre, BPM, key, emotional progression, vocals and arrangement. "
            "A Structured Caption (Global Metadata / Vocal Details / Arrangement) gives the finest control."
        ),
    )
    lyrics: str = Field(
        ...,
        description=(
            "The lyric sheet to sing. Section tags such as [Intro], [Verse], [Chorus] or [Outro] must each "
            "start their own line; text on the same line as a tag is dropped by the checkpoint contract."
        ),
    )
    duration: float = Field(default=30.0, ge=1.0, le=300.0, description="Song length in seconds (1 to 300s).")
    audio_duration: Optional[float] = Field(
        default=None, ge=1.0, le=300.0, description="Alias for `duration` (matches the MiniMax Music 3 API)."
    )
    seed: Optional[int] = Field(default=None, description="Random seed for reproducible songs.")
    num_inference_steps: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Flow-matching denoising steps (default 30).",
    )
    guidance_scale: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Flow-matching classifier-free guidance (default 1.7).",
    )
    sync_mode: bool = Field(default=False, description="Return inline base64 data URI instead of local URL.")
    reference_image_short_edge: Optional[ReferenceImageShortEdge] = Field(default=None, exclude=True)

    @field_validator("reference_image_short_edge", mode="before")
    @classmethod
    def check_reference_image_short_edge(cls, value: Any, info: ValidationInfo) -> Any:
        validate_reference_image_short_edge(value, (info.context or {}).get("partition", "MiniMax-Music-3"))
        return value

    @model_validator(mode="after")
    def _resolve_audio_duration(self) -> "MiniMaxMusic3Input":
        if self.audio_duration is not None:
            self.duration = self.audio_duration
        return self

    model_config = {"extra": "allow"}


class FalLogEntry(BaseModel):
    message: str
    level: str = "INFO"
    source: str = "openfal-strata"
    timestamp: str


class FalQueueStatusResponse(BaseModel):
    status: str  # "IN_QUEUE", "IN_PROGRESS", "COMPLETED", "FAILED"
    request_id: str
    response_url: str
    status_url: str
    cancel_url: str
    queue_position: Optional[int] = None
    logs: Optional[List[FalLogEntry]] = None
    metrics: Optional[Dict[str, Any]] = None


class ProfileSwitchRequest(BaseModel):
    profile_id: str = Field(..., description="Hardware profile ID (e.g., dual_5060ti_32gb, single_5090_32gb)")
    resident_vram_blocks: Optional[int] = Field(
        default=None,
        ge=2,
        le=50,
        description="Optional override for number of MiniMax-H3 DiT blocks pinned in VRAM Counter.",
    )


class ModelDownloadRequest(BaseModel):
    component_id: str = Field(
        default="all",
        description="Model component or bundle ID; see GET /v1/models/status for available components and bundles.",
    )
    quantization: Literal["fp8_e4m3", "int4_awq", "nf4", "bf16"] = Field(
        default="fp8_e4m3",
        description="Use 'fp8_e4m3' for supported FP8/INT8 installs. Other formats are available only for experimental 'strata_repack' tooling.",
    )
    mode: Literal["hf_hub", "runtime_assets", "strata_repack"] = Field(
        default="hf_hub",
        description="'hf_hub' installs supported model assets; 'runtime_assets' repairs metadata and shared dependencies; 'strata_repack' is experimental local packing and does not establish inference readiness.",
    )
    source: Literal["prequantized", "official-bf16"] = Field(
        default="prequantized",
        description="Use 'prequantized' for compatible single-file checkpoints. 'official-bf16' repository layouts are unsupported and fail before downloading.",
    )
    cleanup_raw: bool = Field(
        default=False,
        description="Delete raw BF16 .safetensors files after quantizing into 50-block Strata shards.",
    )
    hf_token: Optional[str] = Field(default=None, description="Optional Hugging Face access token (hf_...).")
    custom_repo_id: Optional[str] = Field(default=None, description="Optional custom Hugging Face repo ID override.")
    run_async: bool = Field(default=True, description="Run download in background thread and return task_id.")

