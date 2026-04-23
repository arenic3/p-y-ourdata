#GPT5.4 generated code -> using the official catalog of RAVE models found at:
#https://acids-ircam.github.io/rave_models_download

#For further experimentation:
#There are many more pretrained models out there, huggingface has quite a few, implementing extra models is easy, add it to the catalog provided
#it has a downloadable ts file url and add it to its name to the model_ids list.
#otherwise you can directly download other models to the rave directory.

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve


MODEL_CATALOG = {
    "sol_ordinario_fast": {
        "file_name": "sol_ordinario_fast.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/sol_ordinario_fast",
    },
    "sol_full": {
        "file_name": "sol_full.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/sol_full",
    },
    "sol_ordinario": {
        "file_name": "sol_ordinario.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/sol_ordinario",
    },
    "musicnet": {
        "file_name": "musicnet.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/musicnet",
    },
    "isis": {
        "file_name": "isis.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/isis",
    },
    "vintage": {
        "file_name": "vintage.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/vintage",
    },
    "percussion": {
        "file_name": "percussion.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/percussion",
    },
    "nasa": {
        "file_name": "nasa.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/nasa",
    },
    "darbouka_onnx": {
        "file_name": "darbouka_onnx.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/darbouka_onnx",
    },
    "vctk": {
        "file_name": "vctk.ts",
        "url": "https://play.forum.ircam.fr/rave-vst-api/get_model/vctk",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official TorchScript RAVE model exports.")
    parser.add_argument("models", nargs="*", help="Model ids to download.")
    parser.add_argument("--list", action="store_true", help="List available model ids and exit.")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("models/rave"),
        help="Directory where the model files will be stored.",
    )
    arguments = parser.parse_args()

    if arguments.list:
        for model_id in MODEL_CATALOG:
            print(model_id)
        return

    model_ids = arguments.models or ["sol_ordinario_fast", "sol_full", "sol_ordinario", "musicnet", "isis", "vintage", "percussion", "nasa", "darbouka_onnx", "vctk"]
    arguments.target_dir.mkdir(parents=True, exist_ok=True)

    for model_id in model_ids:
        if model_id not in MODEL_CATALOG:
            raise SystemExit(f"Unknown model id: {model_id}")
        model = MODEL_CATALOG[model_id]
        target_path = arguments.target_dir / model["file_name"]
        if target_path.exists():
            print(f"Skipping {model_id}: {target_path} already exists")
            continue
        print(f"Downloading {model_id} -> {target_path}")
        urlretrieve(model["url"], target_path)


if __name__ == "__main__":
    main()