"""在 Linux 或 Windows 下构建 Windows 10 64 位纯离线便携版运行包。"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON_VERSION = "3.12.10"
EMBED_ZIP_NAME = f"python-{PYTHON_VERSION}-embed-amd64.zip"
EMBED_ZIP_URL = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/{EMBED_ZIP_NAME}"

DIST_DIR = ROOT_DIR / "dist"
CACHE_DIR = DIST_DIR / ".build_cache"
WHEELS_DIR = CACHE_DIR / "wheels_win64"
OUT_DIR = DIST_DIR / "zh-sarcasm-lab-portable"

WHEEL_REQUIREMENTS = [
    "onnxruntime>=1.17.0",
    "tokenizers>=0.15.0",
    "numpy>=1.24.0",
]

LAUNCH_BAT_TEMPLATE = """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set ZH_SARCASM_PORTABLE=1
echo 正在启动{title}，请勿关闭此窗口...
"%~dp0python\\python.exe" "%~dp0{script_path}"{args}
if errorlevel 1 (
    echo.
    echo 启动异常，请检查上方提示信息。
    pause
)
"""


def _ensure_requirements_ready() -> None:
    onnx_file = ROOT_DIR / "model" / "model_int8.onnx"
    if not onnx_file.is_file():
        raise FileNotFoundError(f"未找到模型文件：{onnx_file}")


def _download_embed_python() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = CACHE_DIR / EMBED_ZIP_NAME
    if not zip_path.is_file():
        print(f"1. 下载 Windows 便携版 Python {PYTHON_VERSION}...")
        urllib.request.urlretrieve(EMBED_ZIP_URL, zip_path)
    else:
        print(f"1. 复用已缓存的 {EMBED_ZIP_NAME}")
    return zip_path


def _download_win_packages() -> None:
    WHEELS_DIR.mkdir(parents=True, exist_ok=True)
    print("2. 下载 Windows 64 位依赖包...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--dest",
            str(WHEELS_DIR),
            "--platform",
            "win_amd64",
            "--python-version",
            "3.12",
            "--implementation",
            "cp",
            "--abi",
            "cp312",
            "--only-binary=:all:",
            *WHEEL_REQUIREMENTS,
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--dest",
            str(WHEELS_DIR),
            "--no-deps",
            "--no-binary=:all:",
            "snownlp>=0.12.3",
        ],
        check=True,
    )


def _setup_python_runtime(embed_zip: Path) -> None:
    py_dir = OUT_DIR / "python"
    py_dir.mkdir(parents=True, exist_ok=True)
    print("3. 解压便携版 Python 与运行依赖...")
    with zipfile.ZipFile(embed_zip, "r") as zf:
        zf.extractall(py_dir)

    pth_files = list(py_dir.glob("python*._pth"))
    if not pth_files:
        raise FileNotFoundError("便携版 Python 中未找到 ._pth 文件")
    pth_path = pth_files[0]
    zip_entry = pth_path.stem.replace("._pth", "") + ".zip"
    # 显式添加根目录(..)与 site-packages，保证导包与相对路径正常
    pth_content = "\n".join([zip_entry, ".", "..", "Lib\\site-packages", "import site", ""])
    pth_path.write_text(pth_content, encoding="utf-8")

    site_packages = py_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)

    for whl_path in sorted(WHEELS_DIR.glob("*.whl")):
        with zipfile.ZipFile(whl_path, "r") as zf:
            zf.extractall(site_packages)

    for tar_path in sorted(WHEELS_DIR.glob("snownlp-*.tar.gz")):
        with tarfile.open(tar_path, "r:gz") as tf:
            members = [
                m
                for m in tf.getmembers()
                if "/snownlp/" in m.name and ".." not in m.name
            ]
            for member in members:
                rel = member.name.split("/snownlp/", 1)[1]
                target = site_packages / "snownlp" / rel
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        target.write_bytes(src.read())

    _prune_site_packages(site_packages)


def _prune_site_packages(site_packages: Path) -> None:
    """清理离线推理用不到的联网组件、原始语料与旧版模型文件。"""
    unused_packages = [
        "hf_xet",
        "huggingface_hub",
        "httpx2",
        "httpcore2",
        "anyio",
        "fsspec",
        "filelock",
        "click",
        "tqdm",
        "yaml",
        "_yaml",
        "idna",
        "truststore",
        "h11",
    ]
    for name in unused_packages:
        pkg_dir = site_packages / name
        if pkg_dir.is_dir():
            shutil.rmtree(pkg_dir)
        for meta_dir in site_packages.glob(f"{name.replace('_', '-')}*.dist-info"):
            shutil.rmtree(meta_dir)
        for meta_dir in site_packages.glob(f"{name}*.dist-info"):
            shutil.rmtree(meta_dir)
    for pth_file in site_packages.glob("*.py"):
        if pth_file.name.startswith("_yaml"):
            pth_file.unlink()

    # snownlp 在 Python 3 下只读取 *.marshal.3，原始训练语料和 Python 2 文件可安全删除
    snow_prune_files = [
        "snownlp/seg/data.txt",
        "snownlp/seg/seg.marshal",
        "snownlp/sentiment/neg.txt",
        "snownlp/sentiment/pos.txt",
        "snownlp/sentiment/sentiment.marshal",
        "snownlp/tag/199801.txt",
        "snownlp/tag/tag.marshal",
    ]
    for rel_file in snow_prune_files:
        target = site_packages / rel_file
        if target.is_file():
            target.unlink()

    # onnxruntime 仅保留核心推理引擎
    for sub in ("transformers", "quantization", "tools", "datasets"):
        ort_sub = site_packages / "onnxruntime" / sub
        if ort_sub.is_dir():
            shutil.rmtree(ort_sub)

    # 清理单元测试目录
    for test_dir in site_packages.rglob("tests"):
        if test_dir.is_dir():
            shutil.rmtree(test_dir)


def _write_launcher(filename: str, title: str, script_path: str, args: str = "") -> None:
    bat_path = OUT_DIR / filename
    arg_suffix = f" {args}" if args else ""
    content = LAUNCH_BAT_TEMPLATE.format(title=title, script_path=script_path, args=arg_suffix)
    with bat_path.open("w", encoding="utf-8", newline="\r\n") as f:
        f.write(content)


def _copy_project_files() -> None:
    print("4. 拷贝项目代码、前端页面与离线模型...")
    shutil.copytree(
        ROOT_DIR / "backend",
        OUT_DIR / "backend",
        ignore=shutil.ignore_patterns("__pycache__", "cache", "*.pyc"),
    )
    shutil.copytree(ROOT_DIR / "frontend", OUT_DIR / "frontend")
    shutil.copytree(
        ROOT_DIR / "sentiscope",
        OUT_DIR / "sentiscope",
        ignore=shutil.ignore_patterns(
            "__pycache__",
            ".venv",
            "checkpoints",
            "docs",
            "scripts",
            "start.bat",
            "requirements.txt",
            ".gitignore",
            "README.md",
            "*.pyc",
        ),
    )
    shutil.copytree(ROOT_DIR / "model", OUT_DIR / "model")
    shutil.copy2(ROOT_DIR / "config.json", OUT_DIR / "config.json")

    _write_launcher("启动演示.bat", "SentiScope 中文情感识别对照台", "sentiscope\\server.py", "--open --preload")
    _write_launcher("启动极简版.bat", "中文情感识别小工具（极简版）", "backend\\server.py")


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def main() -> None:
    _ensure_requirements_ready()
    embed_zip = _download_embed_python()
    _download_win_packages()

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    _setup_python_runtime(embed_zip)
    _copy_project_files()

    total_mb = _dir_size_mb(OUT_DIR)
    print(f"\n打包完成！输出目录：{OUT_DIR}")
    print(f"便携包总体积：{total_mb:.1f} MB")
    print("将整个 zh-sarcasm-lab-portable 文件夹拷入 U 盘，在 Windows 10 上双击「启动演示.bat」即可运行。")


if __name__ == "__main__":
    main()
