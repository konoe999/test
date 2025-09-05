
from __future__ import annotations
import os, json, pathlib
from dataclasses import dataclass
def _config_path():
    base = os.environ.get("APPDATA") or os.path.expanduser("~/.config")
    p = pathlib.Path(base) / "windfarm_program" / "config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def load_config():
    p = _config_path()
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_config(cfg: dict):
    p = _config_path()
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

@dataclass
class Config:
    # GWA ImageServer URL（在 GUI 里粘贴/覆盖更方便）
    GWA_IMAGE_SERVICE_URL: str = ""
    DEFAULT_GWA_HEIGHT: int = 100
    DEFAULT_PIXEL_SIZE_M: float = 250.0

    # OpenTopography
    OPENTOPO_API_KEY: str = "e44e45f56e6dd964c1c2b2f487a7cfe5"
    OPENTOPO_DEMTYPE: str = "COP30"
    OPENTOPO_MAX_TILE_DEG: float = 1.0

    # 绘图
    SPEED_CMAP: str = "viridis"
    FIG_SIZE: tuple = (9, 7)

cfg = Config()