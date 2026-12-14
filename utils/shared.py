from typing import Dict
import os
import os.path as osp
import json
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import sleep

ICON_PATH = 'icons/icon.icns'

PROGRAM_PATH = osp.abspath(osp.dirname(osp.dirname(__file__)))
LOGGING_PATH = osp.join(PROGRAM_PATH, 'logs')

LIBS_PATH = osp.join(PROGRAM_PATH, 'data/libs')

# --- User settings -----------------------------------------------------------
# Every personal setting lives in ONE portable folder so it can be backed up or
# synced as a whole. These constants are the single source of truth for its paths.
USER_SETTING_DIR = osp.join(PROGRAM_PATH, 'user-setting')
CONFIG_PATH = osp.join(USER_SETTING_DIR, 'config.json')
SECRETS_PATH = osp.join(USER_SETTING_DIR, 'secrets.json')
THEME_PATH = osp.join(USER_SETTING_DIR, 'themes.json')
STYLESHEET_PATH = osp.join(USER_SETTING_DIR, 'stylesheet.css')
DEFAULT_TEXTSTYLE_DIR = osp.join(USER_SETTING_DIR, 'textstyles')

# Legacy location, kept only so the one-shot migration below can find old installs.
_LEGACY_CONFIG_DIR = osp.join(PROGRAM_PATH, 'config')
_LEGACY_TEXTSTYLE_DIR = osp.join(_LEGACY_CONFIG_DIR, 'textstyles')


def atomic_write(path, write, *, keep_backup=False):
    """Write a sibling temporary file, then replace the destination in one step."""
    path = osp.abspath(path)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=osp.dirname(path), delete=False) as output:
            temp_path = output.name
            write(output)
            output.flush()
            os.fsync(output.fileno())
        if keep_backup and osp.isfile(path):
            with open(path, 'rb') as old:
                atomic_write(path + '.backup', lambda output: shutil.copyfileobj(old, output))
        for attempt in range(3):
            try:
                os.replace(temp_path, path)
                temp_path = None
                break
            except PermissionError:
                if attempt == 2:
                    raise
                sleep(0.05)
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def migrate_user_settings():
    """Resume moving missing user settings from config/ into user-setting/.

    Runs at import, before anything reads these paths. Idempotent: it never
    clobbers an existing profile.

    config.json / secrets.json / textstyles/ are user-only data and are MOVED.
    themes.json / stylesheet.css ship as tracked defaults in config/ and are
    COPIED, so the repo keeps its pristine defaults for fresh installs.
    """
    os.makedirs(DEFAULT_TEXTSTYLE_DIR, exist_ok=True)
    for name in ('themes.json', 'stylesheet.css'):
        src = osp.join(_LEGACY_CONFIG_DIR, name)
        dst = osp.join(USER_SETTING_DIR, name)
        if osp.isfile(src) and not osp.lexists(dst):
            try:
                with open(src, 'rb') as defaults:
                    atomic_write(dst, lambda output: shutil.copyfileobj(defaults, output))
            except OSError:
                print(f'[user-setting] Could not copy {name}')

    moves = [(osp.join(_LEGACY_CONFIG_DIR, name), osp.join(USER_SETTING_DIR, name))
             for name in ('config.json', 'secrets.json')]
    try:
        styles = os.listdir(_LEGACY_TEXTSTYLE_DIR)
    except FileNotFoundError:
        styles = []
    except OSError:
        styles = []
        print('[user-setting] Could not list legacy text styles')
    moves.extend((osp.join(_LEGACY_TEXTSTYLE_DIR, name), osp.join(DEFAULT_TEXTSTYLE_DIR, name))
                 for name in styles)
    for src, dst in moves:
        if osp.exists(src) and not osp.lexists(dst):
            try:
                shutil.move(src, dst)
            except OSError:
                print(f'[user-setting] Could not migrate {osp.basename(src)}')


if os.environ.get('BT_INPAINT_WORKER') != '1':
    migrate_user_settings()


CONFIG_FONTSIZE_HEADER = 18
CONFIG_FONTSIZE_TABLE = 16
CONFIG_FONTSIZE_CONTENT = 16

CONFIG_COMBOBOX_HEIGHT = 30 
CONFIG_COMBOBOX_SHORT = 200
CONFIG_COMBOBOX_MIDEAN = 332
CONFIG_COMBOBOX_LONG = 468

_size2width = {
    'short': CONFIG_COMBOBOX_SHORT,
    'median': CONFIG_COMBOBOX_MIDEAN,
    'long':CONFIG_COMBOBOX_LONG
}

def size2width(size: str):
    global _size2width
    return _size2width[size]

HORSLIDER_FIXHEIGHT = 36

WIDGET_SPACING_CLOSE = 8
TEXTEDIT_FIXWIDTH = 350

TEXTEFFECT_FIXWIDTH = 400
TEXTEFFECT_MAXHEIGHT = 500

LEFTBAR_WIDTH = 48
LEFTBTN_WIDTH = 28

LDPI = 96.
DPI = 188.75

SCREEN_H = 2160
SCREEN_W = 3840

DEFAULT_FONT_FAMILY = 'Microsoft YaHei UI'
APP_DEFAULT_FONT = 'Microsoft YaHei UI'

WINDOW_BORDER_WIDTH = 4
BOTTOMBAR_HEIGHT = 32
TITLEBAR_HEIGHT = 30

PAGELIST_THUMBNAIL_MAXNUM = 100
PAGELIST_THUMBNAIL_SIZE = 48

FLAG_QT6 = True

SLIDERHANDLE_COLOR = (85,85,96)
FOREGROUND_FONTCOLOR = (93,93,95)

MAX_NUM_LOG = 7

TRANSLATE_DIR = osp.join(PROGRAM_PATH, 'translate')
DISPLAY_LANGUAGE_MAP = {
    "English": "English",
    "简体中文": "zh_CN",
    "Русский": "ru_RU",
    "Português (Brasil)": "pt_BR",
    "한국어": "ko_KR",
    "Español": "es_MX",
    "Hungarian": "hu_HU",
    "Français": "fr_FR"
}
VALID_LANG_SET = set(list(DISPLAY_LANGUAGE_MAP.values()))

for p in os.listdir(TRANSLATE_DIR):
    if p.endswith('.qm'):
        lang = p.replace('.qm', '')
        if lang not in VALID_LANG_SET:
            DISPLAY_LANGUAGE_MAP[lang] = lang

DEFAULT_DISPLAY_LANG = 'English'

USE_PYSIDE6 = False
ON_MACOS = sys.platform == 'darwin'
ON_WINDOWS = sys.platform == 'win32'
HEADLESS = False
HEADLESS_CONTINUOUS = False
DEBUG = False
args = None

FUZZY_MATCH_IMAGE_NAME = False

cache_data: Dict = None
cache_dir: str = osp.join(PROGRAM_PATH, '.btrans_cache')
cache_path: str = osp.join(PROGRAM_PATH, '.btrans_cache/cache.json')
CACHE_UPDATED = False
check_local_file_hash = False

FONT_FAMILIES: set = None
CUSTOM_FONTS = []
pbar = {}
runtime_widget_set = set()

def add_to_runtime_widget_set(widget):
    runtime_widget_set.add(widget)

def remove_from_runtime_widget_set(widget):
    if widget in runtime_widget_set:
        runtime_widget_set.remove(widget)

showed_exception = set()

# it will be set to ui.mainwindow.create_errdialog.emit after UI initialized
create_errdialog_in_mainthread = lambda *args, **kwargs: None

create_infodialog_in_mainthread = lambda *args, **kwargs: None

def load_cache():
    global cache_data
    if cache_data is None:
        if osp.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf8") as file:
                    cache_data = json.load(file)
            except:
                print(f'cached file {cache_path} is invalid')
                cache_data = {}
        else:
            cache_data = {}

def dump_cache():
    global cache_data
    if cache_data is None:
        return
    
    cache_dir = osp.dirname(cache_path)
    if not osp.exists(cache_dir):
        os.makedirs(cache_dir)

    with open(cache_path, "w", encoding="utf8") as file:
        json.dump(cache_data, file, indent=4)

    global CACHE_UPDATED
    CACHE_UPDATED = False

config_name_to_view_widget = {}
action_to_view_config_name = {}
register_view_widget = lambda *args, **kwargs: None
