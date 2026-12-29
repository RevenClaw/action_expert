"""Fetch the pi05_libero weights and the text tokenizer into $OPENPI_DATA_HOME. Public, no Google account needed."""
from openpi.shared import download

CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_libero"
TOKENIZER = "gs://big_vision/paligemma_tokenizer.model"


def fetch(url):
    return download.maybe_download(url, gs={"token": "anon"})


if __name__ == "__main__":
    fetch(TOKENIZER)
    path = fetch(CHECKPOINT)
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    if size < 12.4e9 or not (path / "params").is_dir() or not (path / "assets").is_dir():
        raise SystemExit(f"  [FAIL] {path} looks incomplete ({size / 1e9:.1f} of 12.4 GB). Delete that folder and run this again.")
    print(f"  [ok]   {path} ({size / 1e9:.1f} GB)")
