"""Get only the three course splits from the archived course commit."""
import hashlib
from pathlib import Path
import time
from urllib.request import urlopen

REVISION = "1347d27bbeef34551cee8e9ac4983541487af2f4"
FOLDER = "hw03_lora_tools"
DIGESTS = {'train.jsonl': '57690995b6177670a1ad524a2a8b8d0f0a6db6ad58d401b0c92ed262c6c32c1b', 'test_inputs.jsonl': 'b3ae1cc7d8a05f19eea416c3c41d112c1a41a98320abdbdb6c7eca3adeeee1fa', 'dev.jsonl': 'a602738888273e8690a75e2e3427a115d45112cad1800374749c568d78b905db'}


def download():
    Path("data").mkdir(exist_ok=True)
    for name, digest in DIGESTS.items():
        dest = Path("data")/name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        for revision in (REVISION, "mipt_26f", REVISION):
            url = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{revision}/homeworks/{FOLDER}/data/{name}"
            try:
                with urlopen(url, timeout=90) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Different content at {url}")
                dest.write_bytes(data)
                break
            except (OSError, ValueError) as error:
                print(error)
                time.sleep(2)
        else:
            raise RuntimeError(f"Download failed. Place the original {name} in data/")
    print("Три файла данных проверены.")


if __name__ == "__main__":
    download()
