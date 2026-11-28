# 导入模块
import os
import subprocess

# 获取提交哈希值
commit_hash = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).decode('utf-8').strip()  

# 构造带提交哈希值的版本号
version = "1.4.0.dev." + commit_hash

block_cipher = None

bundled_data = {
    'config': ('stylesheet.css', 'themes.json'),
    'data': ('pkusegscores.json',),
    'data/libs': ('macos_libpatchmatch_inpaint.dylib', 'macos_libopencv_world.4.8.0.dylib'),
    'data/models': (
        'aot_inpainter.ckpt', 'comictextdetector.pt', 'comictextdetector.pt.onnx',
        'lama_large_512px.ckpt', 'lama_mpe.ckpt', 'mit32px_ocr.ckpt',
        'mit48pxctc_ocr.ckpt', 'ocr_ar_48px.ckpt',
    ),
    'data/models/manga-ocr-base': (
        'config.json', 'preprocessor_config.json', 'pytorch_model.bin',
        'special_tokens_map.json', 'tokenizer_config.json', 'vocab.txt',
    ),
    'data/models/pkuseg/postag': ('features.pkl', 'weights.npz'),
    'data/models/pkuseg/spacy_ontonotes': ('features.msgpack', 'weights.npz'),
    'data/models/YuzuMarker.FontDetection': ('name=4x-epoch=18-step=368676.ckpt',),
}

a = Analysis([
        'launch.py',
        ],
    pathex=[],
    binaries=[],
    datas=[
        ('icons', './icons'),
        ('modules', './modules'),
        ('translate', './translate'),
        ('ui', './ui'),
        ('utils', './utils'),
        ('venv/lib/python3.12/site-packages/spacy_pkuseg', './spacy_pkuseg'),
        ('venv/lib/python3.12/site-packages/torchvision', './torchvision'),
        ('venv/lib/python3.12/site-packages/translators', './translators'),
        ('venv/lib/python3.12/site-packages/cryptography', './cryptography'),
        ] + [(os.path.join(directory, name), directory)
             for directory, names in bundled_data.items()
             for name in names if os.path.isfile(os.path.join(directory, name))],
    hiddenimports=[
        'PyQt6',
        'numpy',
        'urllib3',
        'jaconv',
        'torch',
        'torchvision',
        'transformers',
        'fugashi',
        'unidic_lite',
        'tqdm',
        'shapely',
        'pyclipper',
        'einops',
        'termcolor',
        'bs4',
        'deepl',
        'qtpy',
        'sentencepiece',
        'ctranslate2',
        'docx2txt',
        'piexif',
        'keyboard',
        'requests',
        'colorama',
        'openai',
        'httpx',
        'langdetect',
        'srsly',
        'execjs',
        'pathos',
        ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='launch',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='launch',
)
app = BUNDLE(
    coll,
    name='BallonsTranslator.app',
    icon='icons/icon.icns',
    bundle_identifier=None,
    info_plist={
        'CFBundleDisplayName': 'BallonsTranslator',
        'CFBundleName': 'BallonsTranslator',
        'CFBundlePackageType': 'APPL',
        'CFBundleSignature': 'BATR',
        'CFBundleShortVersionString': version,
        'CFBundleVersion': version,
        'CFBundleExecutable': 'launch',
        'CFBundleIconFile': 'icon.icns',
        'CFBundleIdentifier': 'dev.dmmaze.batr',
        'CFBundleInfoDictionaryVersion': '6.0',
        'LSApplicationCategoryType': 'public.app-category.graphics-design',
        'LSEnvironment': {'LANG': 'zh_CN.UTF-8'},
      }
)
