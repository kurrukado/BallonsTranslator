import json, os
import os.path as osp
import copy
from typing import Callable

from . import shared
from .fontformat import FontFormat
from .structures import List, Dict, Config, field, nested_dataclass
from .logger import logger as LOGGER
from .io_utils import json_dump_nested_obj, np, serialize_np

class RunStatus:
    FIN_DET = 1
    FIN_OCR = 2
    FIN_INPAINT = 4
    FIN_TRANSLATE = 8
    FIN_ALL = 15


# --- Auto-save hook ----------------------------------------------------------
# The UI installs a callback here and every mutation of the user-settings
# objects (ProgramConfig and its nested ModuleConfig/DrawPanelConfig) fires it,
# so any add/edit/delete of a setting is persisted without wiring each handler.
# FontFormat is deliberately excluded: it is saved separately by
# save_text_styles() and is mutated constantly while editing text.
_config_change_hook: Callable = None
_config_change_suppressed = False


def set_config_change_hook(fn: Callable):
    global _config_change_hook
    _config_change_hook = fn


def _set_config_change_suppressed(flag: bool):
    global _config_change_suppressed
    _config_change_suppressed = flag


def _fire_config_change_hook(instance=None):
    if _config_change_hook is None or _config_change_suppressed:
        return
    # Only the live settings tree matters; transient config objects (e.g. a
    # throwaway ProgramConfig() used to read one param) must not trigger saves.
    live = globals().get('pcfg')
    if live is None or not (instance is live or instance is live.module or instance is live.drawpanel):
        return
    try:
        _config_change_hook()
    except Exception:
        pass


class _TrackChangesMixin:
    """Notifies the installed hook whenever an attribute is assigned."""

    def __setattr__(self, key, value):
        super().__setattr__(key, value)
        _fire_config_change_hook(self)


@nested_dataclass
class ModuleConfig(_TrackChangesMixin, Config):
    textdetector: str = 'ctd'
    ocr: str = "paddle_ocr"
    inpainter: str = 'lama_large_512px'
    translator: str = "LLM_API_Translator"
    enable_detect: bool = True
    keep_exist_textlines: bool = False
    enable_ocr: bool = True
    enable_translate: bool = True
    enable_inpaint: bool = True
    # 是否在 OCR 后进行字体检测（默认不启用）
    ocr_font_detect: bool = False
    textdetector_params: Dict = field(default_factory=lambda: dict())
    ocr_params: Dict = field(default_factory=lambda: dict())
    translator_params: Dict = field(default_factory=lambda: dict())
    inpainter_params: Dict = field(default_factory=lambda: dict())
    translate_source: str = 'English'
    translate_target: str = 'Tiếng Việt'
    translate_by_textblock: bool = False

    check_need_inpaint: bool = True
    load_model_on_demand: bool = True
    empty_runcache: bool = False
    finish_code: int = 15
    auto_clean_cache_days: int = 0

    def get_params(self, module_key: str, for_saving=False) -> dict:
        d = self[module_key + '_params']
        if not for_saving:
            return d
        sd = {}
        for module_key, module_params in d.items():
            if module_params is None:
                continue
            saving_module_params = {}
            sd[module_key] = saving_module_params
            for pk, pv in module_params.items():
                if pk in {'description'}:
                    continue
                if pk.startswith('__'):
                    continue
                if isinstance(pv, dict) and 'value' in pv:
                    # Unwrap UI param wrappers ({'value': ..., 'type': ...});
                    # plain dict params (e.g. detector label toggles) pass through.
                    pv = pv['value']
                saving_module_params[pk] = pv
        return sd

    def get_saving_params(self, to_dict=True):
        params = copy.copy(self)
        params.ocr_params = self.get_params('ocr', for_saving=True)
        params.inpainter_params = self.get_params('inpainter', for_saving=True)
        params.textdetector_params = self.get_params('textdetector', for_saving=True)
        params.translator_params = self.get_params('translator', for_saving=True)
        if to_dict:
            return params.__dict__
        return params
    
    def stage_enabled(self, idx: int):
        if idx == 0:
            return self.enable_detect
        elif idx == 1:
            return self.enable_ocr
        elif idx == 2:
            return self.enable_translate
        elif idx == 3:
            return self.enable_inpaint
        else:
            raise Exception(f'not supported stage idx: {idx}')
        
    def all_stages_disabled(self):
        return (self.enable_detect or self.enable_ocr or self.enable_translate or self.enable_inpaint) is False

    def __post_init__(self):
        self.update_finish_code()

    def update_finish_code(self):
        self.finish_code = self.enable_detect * RunStatus.FIN_DET + \
            self.enable_ocr * RunStatus.FIN_OCR + \
                self.enable_translate * RunStatus.FIN_TRANSLATE + \
                    self.enable_inpaint * RunStatus.FIN_INPAINT
        

@nested_dataclass
class DrawPanelConfig(_TrackChangesMixin, Config):
    pentool_color: List = field(default_factory=lambda: [0, 0, 0])
    pentool_width: float = 30.
    pentool_shape: int = 0
    inpainter_width: float = 30.
    inpainter_shape: int = 0
    current_tool: int = 0
    rectool_auto: bool = False
    rectool_method: int = 0
    recttool_dilate_ksize: int = 0

@nested_dataclass
class ProgramConfig(_TrackChangesMixin, Config):

    module: ModuleConfig = field(default_factory=lambda: ModuleConfig())
    drawpanel: DrawPanelConfig = field(default_factory=lambda: DrawPanelConfig())
    global_fontformat: FontFormat = field(default_factory=lambda: FontFormat())
    recent_proj_list: List = field(default_factory=lambda: list())
    show_page_list: bool = False
    imgtrans_paintmode: bool = False
    imgtrans_textedit: bool = True
    imgtrans_textblock: bool = True
    mask_transparency: float = 0.
    original_transparency: float = 0.
    open_recent_on_startup: bool = True 

    let_fntsize_flag: int = 0
    let_fntstroke_flag: int = 0
    let_fntcolor_flag: int = 0
    let_fnt_scolor_flag: int = 0
    let_fnteffect_flag: int = 1
    let_alignment_flag: int = 0
    let_writing_mode_flag: int = 0
    let_family_flag: int = 0
    let_autolayout_flag: bool = True
    let_uppercase_flag: bool = True
    let_show_only_custom_fonts_flag: bool = False
    let_textstyle_indep_flag: bool = False
    text_styles_path: str = osp.join(shared.DEFAULT_TEXTSTYLE_DIR, 'default.json')

    fsearch_case: bool = False
    fsearch_whole_word: bool = False
    fsearch_regex: bool = False
    fsearch_range: int = 0
    gsearch_case: bool = False
    gsearch_whole_word: bool = False
    gsearch_regex: bool = False
    gsearch_range: int = 0

    darkmode: bool = False
    textselect_mini_menu: bool = True
    fold_textarea: bool = False
    show_source_text: bool = True
    show_trans_text: bool = True
    saladict_shortcut: str = "Alt+S"
    search_url: str = "https://www.google.com/search?q="
    ocr_sublist: List = field(default_factory=lambda: list())
    restore_ocr_empty: bool = False
    pre_mt_sublist: List = field(default_factory=lambda: list())
    mt_sublist: List = field(default_factory=lambda: list())
    display_lang: str = field(default_factory=lambda: shared.DEFAULT_DISPLAY_LANG) # to always apply shared.DEFAULT_DISPLAY_LANG
    imgsave_quality: int = 100
    imgsave_ext: str = '.png'
    intermediate_imgsave_ext: str = '.png'
    show_text_style_preset: bool = True
    expand_tstyle_panel: bool = True
    show_text_effect_panel: bool = True
    expand_teffect_panel: bool = True
    text_advanced_format_panel: bool = True
    expand_tadvanced_panel: bool = True

    @staticmethod
    def load(cfg_path: str):
        
        with open(cfg_path, 'r', encoding='utf8') as f:
            config_dict = json.loads(f.read())

        # for backward compatibility
        if 'dl' in config_dict:
            dl = config_dict.pop('dl')
            if not 'module' in config_dict:
                if 'textdetector_setup_params' in dl:
                    textdetector_params = dl.pop('textdetector_setup_params')
                    dl['textdetector_params'] = textdetector_params
                if 'inpainter_setup_params' in dl:
                    inpainter_params = dl.pop('inpainter_setup_params')
                    dl['inpainter_params'] = inpainter_params
                if 'ocr_setup_params' in dl:
                    ocr_params = dl.pop('ocr_setup_params')
                    dl['ocr_params'] = ocr_params
                if 'translator_setup_params' in dl:
                    translator_params = dl.pop('translator_setup_params')
                    dl['translator_params'] = translator_params
                config_dict['module'] = dl

        if 'module' in config_dict:
            module_cfg = config_dict['module']
            valid_translators = {'LLM_API_Translator', 'Copy Source', 'None'}
            if module_cfg.get('translator') not in valid_translators:
                module_cfg['translator'] = 'LLM_API_Translator'

        return ProgramConfig(**config_dict)
    

pcfg = ProgramConfig()
text_styles: List[FontFormat] = []
active_format: FontFormat = None

def load_textstyle_from(p: str, raise_exception = False):

    if not osp.exists(p):
        LOGGER.warning(f'Text style {p} does not exist.')
        return

    try:
        with open(p, 'r', encoding='utf8') as f:
            style_list = json.loads(f.read())
            styles_loaded = []
            for style in style_list:
                try:
                    styles_loaded.append(FontFormat(**style))
                except Exception as e:
                    LOGGER.warning(f'Skip invalid text style: {style}')
    except Exception as e:
        LOGGER.error(f'Failed to load text style from {p}: {e}')
        if raise_exception:
            raise e
        return

    global text_styles, pcfg
    if len(text_styles) > 0:
        text_styles.clear()
    text_styles.extend(styles_loaded)
    pcfg.text_styles_path = p

def load_config(config_path: str = shared.CONFIG_PATH):
    if config_path != shared.CONFIG_PATH:
        shared.CONFIG_PATH = config_path
        LOGGER.info(f'Using specified config file at {shared.CONFIG_PATH}')

    if osp.exists(shared.CONFIG_PATH):
        try:
            config = ProgramConfig.load(shared.CONFIG_PATH)
        except Exception as e:
            LOGGER.exception(e)
            LOGGER.warning("Failed to load config file, using default config")
            config = ProgramConfig()
    else:
        LOGGER.info(f'{shared.CONFIG_PATH} does not exist, new config file will be created.')
        config = ProgramConfig()
    
    global pcfg
    # Loading must never schedule an autosave.
    _set_config_change_suppressed(True)
    try:
        pcfg.merge(config)

        p = pcfg.text_styles_path
        if p and osp.normcase(osp.dirname(osp.abspath(p))) == osp.normcase(shared._LEGACY_TEXTSTYLE_DIR):
            migrated_path = osp.join(shared.DEFAULT_TEXTSTYLE_DIR, osp.basename(p))
            if osp.isfile(migrated_path):
                p = pcfg.text_styles_path = migrated_path
        if not p or not osp.exists(p):
            dp = osp.join(shared.DEFAULT_TEXTSTYLE_DIR, 'default.json')
            if p != dp and osp.exists(dp):
                p = dp
                LOGGER.warning(f'Text style {p} does not exist, use the default from {dp}.')
            else:
                shared.atomic_write(dp, lambda output: output.write(b'[]'))
                p = dp
                LOGGER.info(f'New text style file created at {dp}.')
        load_textstyle_from(p)
    finally:
        _set_config_change_suppressed(False)


def json_dump_program_config(obj, **kwargs):
    def _default(obj):
        if isinstance(obj, (np.ndarray, np.ScalarType)):
            return serialize_np(obj)
        elif isinstance(obj, ModuleConfig):
            return obj.get_saving_params()
        return obj.__dict__
    return json.dumps(obj, default=lambda o: _default(o), ensure_ascii=False, **kwargs)


def save_config():
    global pcfg
    # Serializing pcfg assigns to a copy (get_saving_params); suppress the change
    # hook so writing the file never schedules another save.
    _set_config_change_suppressed(True)
    try:
        payload = json_dump_program_config(pcfg).encode('utf-8')
        shared.atomic_write(shared.CONFIG_PATH, lambda output: output.write(payload))
        LOGGER.info('Config saved')
        return True
    except Exception:
        LOGGER.exception(f'Failed to save config to {shared.CONFIG_PATH}')
        return False
    finally:
        _set_config_change_suppressed(False)

def save_text_styles(raise_exception = False):
    global pcfg, text_styles
    try:
        os.makedirs(osp.dirname(osp.abspath(pcfg.text_styles_path)), exist_ok=True)
        payload = json_dump_nested_obj(text_styles).encode('utf-8')
        shared.atomic_write(pcfg.text_styles_path, lambda output: output.write(payload))
    except Exception:
        LOGGER.exception(f'Failed to save text style to {pcfg.text_styles_path}')
        if raise_exception:
            raise
        return False

    LOGGER.info('Text style saved')
    return True
