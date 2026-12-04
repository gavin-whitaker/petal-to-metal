# Cross-platform PyInstaller spec for Multimodal Assistant (macOS .app & Windows .exe).
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent

datas = [
    (str(ROOT / "config" / "config.yaml"), "config"),
    (str(ROOT / "models" / "pretrained"), "models/pretrained"),
    (str(ROOT / "models" / "trained"), "models/trained"),
]
if (ROOT / "data" / "raw" / "hand_features.csv").exists():
    datas.append((str(ROOT / "data" / "raw" / "hand_features.csv"), "data/raw"))

datas += collect_data_files("mediapipe", includes=["**/*.tflite", "**/*.binarypb", "**/*.txt"])
binaries = collect_dynamic_libs("mediapipe")

hiddenimports = [
    "sklearn.svm",
    "sklearn.ensemble",
    "sklearn.pipeline",
    "sklearn.preprocessing",
]
if sys.platform == "darwin":
    hiddenimports += ["AppKit", "Quartz", "Foundation"]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=[
        "seaborn", "tkinter", "jupyter", "notebook", "kaggle",
        "pytest", "torchvision", "torchaudio", "tensorboard", "tensorflow", "jax", "jaxlib",
        "IPython", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
        "PySide6.QtQuick", "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.QtCharts",
        "PySide6.QtDataVisualization", "PySide6.QtMultimedia", "PySide6.QtPdf",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

icon_file = None
if sys.platform == "darwin" and (ROOT / "packaging" / "MultimodalAssistant.icns").exists():
    icon_file = str(ROOT / "packaging" / "MultimodalAssistant.icns")
elif sys.platform == "win32" and (ROOT / "packaging" / "MultimodalAssistant.ico").exists():
    icon_file = str(ROOT / "packaging" / "MultimodalAssistant.ico")

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Multimodal Assistant",
    console=False,
    argv_emulation=False,
    icon=icon_file,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Multimodal Assistant")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Multimodal Assistant.app",
        icon=icon_file,
        bundle_identifier="com.gavinwhitaker.multimodalassistant",
        version="1.0.0",
        info_plist={
            "CFBundleDisplayName": "Multimodal Assistant",
            "LSMinimumSystemVersion": "12.0",
            "NSHighResolutionCapable": True,
            "NSCameraUsageDescription":
                "Multimodal Assistant watches your hand and face through the camera to recognize gestures.",
            "NSAppleEventsUsageDescription":
                "Multimodal Assistant runs your macros, such as tiling windows or controlling apps.",
        },
    )
