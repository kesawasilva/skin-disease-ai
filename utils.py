import json
from pathlib import Path

INFO_PATH = Path("disease_info.json")


def load_info():
    if INFO_PATH.exists():
        return json.loads(INFO_PATH.read_text(encoding="utf-8"))
    return {}


def save_info(info):
    INFO_PATH.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def pretty_name(folder_name):
    return folder_name.replace("_", " ")