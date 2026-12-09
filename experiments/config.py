from pathlib import Path
import json
def load_config(path: str) -> dict:
    text=Path(path).read_text()
    if path.endswith((".yaml",".yml")):
        try:
            import yaml; return yaml.safe_load(text)
        except ImportError as error: raise RuntimeError("Install PyYAML to use YAML configs, or use JSON.") from error
    return json.loads(text)
