"""Application settings."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Runtime settings for OCR markdown service."""

    OCR_DEVICE: str = "cpu"
    OCR_MAX_FILE_MB: int = 80
    OCR_CACHE_DIR: str = "./cache"

    VINTERN_MODEL_ID: str = "5CD-AI/Vintern-1B-v3_5"
    VINTERN_IMAGE_SIZE: int = 448
    VINTERN_MAX_PATCHES: int = 6
    VINTERN_MAX_NEW_TOKENS: int = 2048
    VINTERN_NUM_BEAMS: int = 1
    VINTERN_REPETITION_PENALTY: float = 2.5
    VINTERN_DO_SAMPLE: bool = False

    PDF_DPI: int = 160
    PDF_MAX_PAGES: int = 20

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()