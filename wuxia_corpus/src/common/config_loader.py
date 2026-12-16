"""
Configuration loader for corpus processing pipeline.
Centralizes all paths and parameters from config.yaml.
"""

from pathlib import Path
import yaml


class CorpusConfig:
    """Load and manage corpus configuration."""

    def __init__(self, config_path=None):
        if config_path is None:
            current = Path(__file__).resolve().parent
            while True:
                candidate = current / "config.yaml"
                if candidate.exists():
                    config_path = candidate
                    break
                if current == current.parent:
                    break
                current = current.parent

        if config_path is None:
            raise FileNotFoundError("config.yaml not found")

        self.config_path = Path(config_path).resolve()
        self.base_dir = self.config_path.parent
        self._config = self._load_config()

    def _load_config(self):
        """Load YAML configuration."""
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def get_dataset_config(self, dataset_name):
        """Get configuration for a specific dataset."""
        return self._config["datasets"][dataset_name]

    def get_dataset_path(self, dataset_name, path_type, variant_name=None):
        """
        Get full path for a dataset directory.

        Args:
            dataset_name: 'awe', 'condor', or 'gu'
            path_type: 'raw', 'segmented', or 'processed'
            variant_name: Optional variant for multi-volume datasets
                (e.g., 'condor_1', 'condor_2', 'condor_3')

        Returns:
            Path object
        """
        dataset_config = self.get_dataset_config(dataset_name)
        key = f"{path_type}_dir"

        if variant_name and "variants" in dataset_config:
            variant = next(
                (v for v in dataset_config["variants"] if v["name"] == variant_name),
                None,
            )
            if variant is None:
                raise ValueError(
                    f"Unknown variant '{variant_name}' for dataset '{dataset_name}'"
                )
            if key in variant:
                return self.base_dir / variant[key]

        if key not in dataset_config:
            raise KeyError(
                f"'{key}' not configured at top level for dataset '{dataset_name}'; "
                "specify variant_name if applicable."
            )
        return self.base_dir / dataset_config[key]

    def get_alignment_config(self):
        """Return the parameters for the built-in N-M aligner."""
        return self._config["alignment"]

    def get_script_path(self, script_type, subkey=None):
        """Get path to a configured script file.

        Supports either ``get_script_path("preprocessing", "chinese")`` or
        delimited names such as ``get_script_path("preprocessing_chinese")`` /
        ``get_script_path("preprocessing.pdf_reader")``.
        """
        if subkey is None:
            if "." in script_type:
                section_name, subkey = script_type.split(".", 1)
            elif "_" in script_type:
                section_name, subkey = script_type.split("_", 1)
            else:
                section_name = script_type
        else:
            section_name = script_type

        section = self._config.get(section_name)
        if not isinstance(section, dict):
            return None

        if subkey is not None:
            entry = section.get(subkey)
            if isinstance(entry, dict) and entry.get("script"):
                return self.base_dir / entry["script"]
            return None

        if section.get("script"):
            return self.base_dir / section["script"]
        return None

    def get_logs_dir(self):
        """Get logs directory."""
        return self.base_dir / self._config["output"]["logs_dir"]

    def ensure_dirs(self, *paths):
        """Create directories if they don't exist."""
        for path in paths:
            Path(path).mkdir(parents=True, exist_ok=True)


# Singleton instance
_config_instance = None


def get_config():
    """Get singleton config instance."""
    global _config_instance
    if _config_instance is None:
        _config_instance = CorpusConfig()
    return _config_instance
