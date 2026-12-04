"""Download and verify the five source snapshots used by the demo."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DOCUMENTS = {
    "rag_original_paper.pdf": (
        "https://arxiv.org/pdf/2005.11401v4",
        "23e3249e9a1e75418d82efecab0ea8c4d033b89c93742f63208d47ce01f21233",
    ),
    "qwen2_5_tech_report.pdf": (
        "https://arxiv.org/pdf/2412.15115v2",
        "73b3292bead3ac8896679d3ac8be87439756faf356566cbda3ccc8a3dc7d79d3",
    ),
    "deepseek_r1_paper.pdf": (
        "https://arxiv.org/pdf/2501.12948v2",
        "b191b0a365a64b4ab2791d117069ed17a2933d03554a662ced58b37df52018f4",
    ),
    "fastapi_readme.md": (
        "https://raw.githubusercontent.com/fastapi/fastapi/6847b5dacdc37340157520dd47fb4a3657439796/README.md",
        "08b41549d83af51e20bc8a358f0c77fe0d82e0bd61e567c550d375ae1ddd6033",
    ),
    "vllm_readme.md": (
        "https://raw.githubusercontent.com/vllm-project/vllm/441a9755dd4fdc810eec4778c5acba2d8d2ac85a/README.md",
        "ba4998a8520051250ec81c60187203745e6bc0b9c197af6e1b6a73143f5e575e",
    ),
}


def download_documents(directory: Path = RAW_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in DOCUMENTS.items():
        target = directory / name
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == expected:
            print(f"[OK] {name} (already verified)")
            continue
        request = Request(url, headers={"User-Agent": "Hybrid-RAG-Lab/1.0"})
        with urlopen(request, timeout=30) as response:
            contents = response.read()
        if sha256(contents).hexdigest() != expected:
            raise ValueError(f"{name}: SHA-256 mismatch for {url}")
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            pending = Path(temporary.name)
            try:
                temporary.write(contents)
                temporary.close()
                pending.replace(target)
            finally:
                temporary.close()
                pending.unlink(missing_ok=True)
        print(f"[OK] {name} ({len(contents) / 1024:.1f} KB)")


if __name__ == "__main__":
    try:
        download_documents()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Download failed: {error}") from None
