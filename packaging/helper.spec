from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parent
stage = root / "build/helper-release/stage"
datas = [(str(stage), ".")]
datas += collect_data_files("poke_env")
datas += collect_data_files("certifi")
for package in ("poke-env", "numpy", "python-dotenv", "PySide6", "frida", "certifi"):
    datas += copy_metadata(package)
a = Analysis(
    [str(root / "scripts/run_portable_helper.py")],
    pathex=[str(root), str(root / "build/helper-build-tools")],
    datas=datas,
    hiddenimports=["frida", "src.cv_bridge.direct_reader", "src.battle_helper.ui.desktop_services",
                   "src.battle_helper.upstream_data",
                   "src.battle_helper.meta_cache", "src.battle_helper.meta_refresh"],
    excludes=["torch", "easyocr", "ultralytics", "pytesseract", "cv2", "imagehash", "PIL", "scipy", "pywt",
              "stable_baselines3", "sb3_contrib",
              "matplotlib", "pandas", "sklearn", "tensorboard", "pytest", "IPython",
              "psutil", "yaml", "werkzeug", "flask", "jinja2", "markupsafe", "setuptools", "pip", "wheel",
              "src.cv_bridge.action_executor", "src.cv_bridge.perception", "src.training"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="PokemonChampHelper", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="PokemonChampHelper", upx=False)
