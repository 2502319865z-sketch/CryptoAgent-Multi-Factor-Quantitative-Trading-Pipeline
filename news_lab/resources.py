"""Pinned, checksum-verified research assets. Never enable remote model code."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MODEL_REV = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
DLT_REV = "b52bfb8b3ec099924a52f6f4bfd1a8ac6c89c9e1"
COINDESK_REV = "d7bbdb7360291a81328d121080102f86258139b9"
VADER_REV = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
CRYPTOLIN_REV = "4b1daf5fc8c6fed7d739983591ee018c4f001cda"
CORPORA = {"dlt": "dlt.parquet", "coindesk": "coindesk.csv", "cryptolin": "cryptolin.csv"}
HUB = "https://huggingface.co"
FINBERT = f"{HUB}/ProsusAI/finbert/resolve/{MODEL_REV}"
DLT = f"{HUB}/datasets/ExponentialScience/DLT-Sentiment-News/resolve/{DLT_REV}"
ARCHIVE = f"{HUB}/datasets/maryamfakhari/crypto-news-coindesk-2020-2025/resolve/{COINDESK_REV}"


@dataclass(frozen=True)
class Resource:
    url: str
    sha256: str


ASSETS = {
    "cryptolin.csv": Resource(
        f"https://raw.githubusercontent.com/manoelgadi/CryptoLin/{CRYPTOLIN_REV}/CryptoLin_IE.csv",
        "2e341ecb64641e98989215a4b3aadd11b55e030b10512bd704d20fcf99bc713a",
    ),
    "dlt.parquet": Resource(
        f"{DLT}/data/train-00000-of-00001.parquet",
        "ed56e8673e9dfb5c59577dc01de54e7c63184ad56bf8c5f6fabc92a0abe408a5",
    ),
    "coindesk.csv": Resource(
        f"{ARCHIVE}/coindesk-crypto-news-2020-2025.csv",
        "d17b24d672c6e343ce43e267c2ab5c37438edbb88004d8548e626ba28bd2339c",
    ),
    "vader_lexicon.zip": Resource(
        f"https://raw.githubusercontent.com/nltk/nltk_data/{VADER_REV}/packages/sentiment/vader_lexicon.zip",
        "8adba4294eef3964d820bf655e37e61bdc3a341994356af59b74fb3b4a36ce5c",
    ),
}
for file, checksum in {
    "config.json": "f6449ddda85eb726207a40be59c0cd3bd4b142ccb27298d5e45f9ae3396b1abe",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "ffc7913f6084b138dad68de5a0c2f0ee25ac983709260901e01f53be5796b9d9",
    "model.safetensors": "e5897858ff819aad7629b96ce521ae5477952d03634ef5dd30ed2d76357a9f00",
}.items():
    ASSETS[f"finbert/{file}"] = Resource(f"{FINBERT}/{file}", checksum)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure(cache: Path, key: str, offline: bool, *, asset: Resource | None = None) -> Path:
    """Extra research archives are opt-in and never downloaded by the original demo."""
    asset = ASSETS[key] if asset is None else asset
    path = cache / key
    if path.is_file():
        if digest(path) != asset.sha256:
            raise ValueError(f"Checksum mismatch for {path}. Move it aside before downloading again.")
        return path
    if offline:
        raise FileNotFoundError(f"Offline cache missing {path}. Run once online.")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {key}", flush=True)
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        with session.get(asset.url, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
    try:
        if digest(tmp) != asset.sha256:
            raise ValueError(f"Checksum mismatch on download of {key}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def prepare(cache: Path, offline=False, *, source="dlt"):
    if source not in {*CORPORA, "local"}:
        raise ValueError(f"Unknown corpus: {source}")
    for key in ASSETS:
        if key in CORPORA.values() and key != CORPORA.get(source):
            continue
        ensure(cache, key, offline)
