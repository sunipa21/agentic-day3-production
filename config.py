"""
Configuration management for the production agent.

Handles environment setup, logging configuration, and global settings.
"""

import logging
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ===== LOGGING CONFIGURATION =====
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("config")

# ===== PATH CONFIGURATION =====
PROJECT_ROOT = Path(__file__).parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# ===== DEFAULT SETTINGS =====
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_SESSION_BUDGET_USD = 0.10
DEFAULT_MAX_RETRIES = 3
DEFAULT_CIRCUIT_BREAKER_THRESHOLD = 5
DEFAULT_CIRCUIT_BREAKER_TIMEOUT = 60.0  # seconds

# ===== SESSION DEFAULTS =====
SESSION_ID_PREFIX = "session"


def get_prompts_dir() -> Path:
    """Get prompts directory path."""
    return PROMPTS_DIR


def validate_config() -> bool:
    """
    Validate configuration.

    Returns:
        True if config is valid
    """
    if not PROMPTS_DIR.exists():
        logger.warning(f"Prompts directory not found: {PROMPTS_DIR}")
        return False
    return True
