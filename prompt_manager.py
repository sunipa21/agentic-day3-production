"""
Prompt Manager – Handles versioning and compilation of production prompts.
Implements file-based prompt versioning with Git for auditability.
"""

import yaml
from pathlib import Path
from typing import Dict, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class PromptManager:
    """Manages versioned prompts stored as YAML files."""

    def __init__(self, prompts_dir: str = "prompts"):
        """Initialize prompt manager with directory path."""
        self.prompts_dir = Path(prompts_dir)
        if not self.prompts_dir.exists():
            self.prompts_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created prompts directory: {self.prompts_dir}")

    def load_prompt(self, filename: str) -> Dict[str, Any]:
        """
        Load a prompt YAML file.

        Args:
            filename: Name of YAML file (e.g., "support_agent_v1.yaml")

        Returns:
            Dictionary containing prompt data
        """
        prompt_file = self.prompts_dir / filename

        if not prompt_file.exists():
            raise ValueError(f"Prompt not found: {prompt_file}")

        with open(prompt_file, "r", encoding="utf-8") as f:
            prompt_data = yaml.safe_load(f)

        # Add metadata
        prompt_data["loaded_at"] = datetime.utcnow().isoformat()
        prompt_data["file_path"] = str(prompt_file)

        logger.info(f"Loaded prompt: {filename} (v{prompt_data.get('version', 'unknown')})")
        return prompt_data

    def compile_system_prompt(self, prompt_data: Dict[str, Any]) -> str:
        """
        Compile the full system prompt from YAML data.

        Layers (Sandwich Defense):
        1. Security guards (top)
        2. Role & Constraints
        3. Context & Examples
        4. Security guards (bottom)

        Args:
            prompt_data: Dictionary loaded from YAML

        Returns:
            Full system prompt string
        """
        security_top = prompt_data.get("security_top", "")
        security_bottom = prompt_data.get("security_bottom", "")
        system_prompt = prompt_data.get("system_prompt", "")

        # Compile full prompt with sandwich defense
        compiled = f"""
{security_top}

{system_prompt}

{security_bottom}
""".strip()

        logger.debug(f"Compiled system prompt ({len(compiled)} chars)")
        return compiled
