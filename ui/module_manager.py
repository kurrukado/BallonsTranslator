import os
import time
from queue import Queue
from threading import Event
from typing import Union, List, Callable
import os.path as osp

import numpy as np
from qtpy.QtCore import QThread, Signal, QObject, QLocale
from qtpy.QtWidgets import QFileDialog

from .funcmaps import get_maskseg_method
from utils.logger import logger as LOGGER
from utils.registry import Registry
from utils.imgproc_utils import enlarge_window, get_block_mask
from utils.io_utils import text_is_empty
from modules.translators import MissingTranslatorParams
from modules.base import BaseModule, soft_empty_cache
from modules import INPAINTERS, TRANSLATORS, TEXTDETECTORS, OCR, \
    GET_VALID_TRANSLATORS, GET_VALID_TEXTDETECTORS, GET_VALID_INPAINTERS, GET_VALID_OCR, \
    BaseTranslator, InpainterBase, TextDetectorBase, OCRBase, merge_config_module_params
import modules
modules.translators.SYSTEM_LANG = QLocale.system().name()
from utils.textblock import TextBlock, sort_regions
from utils import shared
from utils.message import create_error_dialog
from .custom_widget import ImgtransProgressMessageBox, ParamComboBox
from .configpanel import ConfigPanel
from utils.proj_imgtrans import ProjImgTrans
from utils.config import pcfg, RunStatus, save_config
cfg_module = pcfg.module


class ModuleThread(QThread):

    finish_set_module = Signal()
    _failed_set_module_msg = 'Failed to set module.'

    def __init__(self, module_key: str, MODULE_REGISTER: Registry, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.job = None
        self.module: Union[TextDetectorBase, BaseTranslator, InpainterBase, OCRBase] = None
        self.module_register = MODULE_REGISTER
        self.module_key = module_key

        self.imgtrans_proj: ProjImgTrans = None
        self.stop_event = Event()

    def _set_module(self, module_name: str, *, preload=True):
        old_module = self.module
        try:
            module: Union[TextDetectorBase, BaseTranslator, InpainterBase, OCRBase] \
                = self.module_register.module_dict[module_name]
            params = cfg_module.get_params(self.module_key)[module_name]
            if params is not None:
                self.module = module(**params)
            else:
                self.module = module()
            if preload and not pcfg.module.load_model_on_demand:
                self.module.load_model()
            if old_module is not None:
                del old_module
        except Exception as e:
            self.module = old_module
            create_error_dialog(e, self._failed_set_module_msg)

        self.finish_set_module.emit()

    def requestStop(self):
        self.stop_event.set()

    def run(self):
        job, self.job = self.job, None
        try:
            if job is not None:
                job()
        except Exception as e:
            if not self.stop_event.is_set():
                create_error_dialog(e, self.tr('Worker Failed.'), 'WorkerFailed')


class InpaintThread(ModuleThread):

    finish_inpaint = Signal(dict)
    inpainting = False    
    inpaint_failed = Signal()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__('inpainter', INPAINTERS, *args, **kwargs)
        self._isolated_worker = None
        self._isolated_model_name = None
        if executable := os.environ.get('BT_RUST_INPAINT_EXE'):
            from utils.inpaint_worker import InpaintWorker
            self._isolated_worker = InpaintWorker(executable)

    @property
    def inpainter(self) -> InpainterBase:
        return self.module

    def _set_module(self, module_name: str):
        self.close_worker()
        previous = self.module
        super()._set_module(module_name, preload=self._isolated_worker is None)
        if self.module is not previous:
            self._isolated_model_name = module_name

    def setInpainter(self, inpainter: str):
        self.job = lambda : self._set_module(inpainter)
        self.start()

    def close_worker(self):
        if self._isolated_worker is not None:
            self._isolated_worker.close()

    def requestStop(self):
        if self._isolated_worker is not None:
            super().requestStop()

    def run_inpaint(self, img, mask, blocks=None, *, stop_event=None):
        if mask is None or not np.any(mask):
            return img
        inpainter = self.inpainter
        if self._isolated_worker is None:
            return inpainter.inpaint(img, mask, blocks)
        name = self._isolated_model_name or inpainter.name
        return self._isolated_worker.inpaint(name, inpainter.params or {}, img, mask, blocks,
                                             stop_event=stop_event, check_need_inpaint=False)

    def inpaint(self, img: np.ndarray, mask: np.ndarray, img_key: str = None, inpaint_rect=None):
        self.stop_event.clear()
        self.job = lambda : self._inpaint(img, mask, img_key, inpaint_rect)
        self.start()
    
    def _inpaint(self, img: np.ndarray, mask: np.ndarray, img_key: str = None, inpaint_rect=None):
        self.inpainting = True
        try:
            inpainted = self.run_inpaint(img, mask, stop_event=self.stop_event)
            if self.stop_event.is_set():
                self.inpaint_failed.emit()
                return
            inpaint_dict = {
                'inpainted': inpainted,
                'img': img,
                'mask': mask,
                'img_key': img_key,
                'inpaint_rect': inpaint_rect
            }
            self.finish_inpaint.emit(inpaint_dict)
        except Exception as e:
            if not self.stop_event.is_set():
                create_error_dialog(e, self.tr('Inpainting Failed.'), 'InpaintFailed')
            self.inpaint_failed.emit()
        finally:
            self.inpainting = False


class TextDetectThread(ModuleThread):
    
    finish_detect_page = Signal(str)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__('textdetector', TEXTDETECTORS, *args, **kwargs)

    def setTextDetector(self, textdetector: str):
        self.job = lambda : self._set_module(textdetector)
        self.start()

    @property
    def textdetector(self) -> TextDetectorBase:
        return self.module


class OCRThread(ModuleThread):

    finish_ocr_page = Signal(str)
    def __init__(self, *args, **kwargs) -> None:
        super().__init__('ocr', OCR, *args, **kwargs)

    def setOCR(self, ocr: str):
        self.job = lambda : self._set_module(ocr)
        self.start()
    
    @property
    def ocr(self) -> OCRBase:
        return self.module


class TranslateThread(ModuleThread):

    finish_translate_page = Signal(str, object)
    progress_changed = Signal(int)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__('translator', TRANSLATORS, *args, **kwargs)
        self.translator: BaseTranslator = self.module
        self.pipeline_pagekey_queue = None

    def _set_translator(self, translator: str):
        
        old_translator = self.translator
        source, target = cfg_module.translate_source, cfg_module.translate_target
        if self.translator is not None:
            if self.translator.name == translator:
                return
        
        try:
            params = cfg_module.translator_params[translator]
            translator_module: BaseTranslator = TRANSLATORS.module_dict[translator]
            if params is not None:
                self.translator = translator_module(source, target, raise_unsupported_lang=False, **params)
            else:
                self.translator = translator_module(source, target, raise_unsupported_lang=False)
            cfg_module.translate_source = self.translator.lang_source
            cfg_module.translate_target = self.translator.lang_target
            cfg_module.translator = self.translator.name
        except Exception as e:
            if old_translator is None:
                default_cls = TRANSLATORS.module_dict.get('LLM_API_Translator') or TRANSLATORS.module_dict.get('Copy Source') or next(iter(TRANSLATORS.module_dict.values()), None)
                if default_cls is not None:
                    old_translator = default_cls('English', 'Tiếng Việt', raise_unsupported_lang=False)
            self.translator = old_translator
            msg = self.tr('Failed to set translator ') + translator
            create_error_dialog(e, msg, 'FailedSetTranslator')

        self.module = self.translator
        self.finish_set_module.emit()

    def setTranslator(self, translator: str):
        self.job = lambda : self._set_translator(translator)
        self.start()

    def _extract_page_context(self, page_key: str) -> dict:
        context = {}
        if hasattr(self, "imgtrans_proj") and self.imgtrans_proj is not None:
            try:
                curr_idx = self.imgtrans_proj.pagename2idx(page_key)
                if curr_idx > 0:
                    prev_page_name = self.imgtrans_proj.idx2pagename(curr_idx - 1)
                    if prev_page_name in self.imgtrans_proj.pages:
                        prev_blks = self.imgtrans_proj.pages[prev_page_name]
                        from modules.translators.context_engine import DialogueItem
                        history = []
                        for blk in prev_blks:
                            txt = blk.get_text() if hasattr(blk, "get_text") else str(blk)
                            if txt.strip():
                                history.append(
                                    DialogueItem(
                                        id=len(history) + 1,
                                        source=txt,
                                        translated=getattr(blk, "translation", None),
                                        speaker=getattr(blk, "speaker", None),
                                    )
                                )
                        if history:
                            context["dialogue_history"] = history
                if hasattr(self.imgtrans_proj, "img_array") and self.imgtrans_proj.img_array is not None:
                    context["img_shape"] = self.imgtrans_proj.img_array.shape[:2]
            except Exception:
                pass
        return context

    def _translate_page(self, page_dict, page_key: str, stop_event: Event, page_context=None):
        if stop_event.is_set():
            return False
        page = page_dict[page_key]
        previous = [(blk.translation, blk.emotion_tag) for blk in page]
        if page_context is None:
            page_context = self._extract_page_context(page_key)
        success = False
        try:
            self.translator.translate_textblk_lst(page, page_context=page_context)
            if not stop_event.is_set():
                if any(blk.get_text().strip() and not blk.translation.strip() for blk in page):
                    raise ValueError(f"Incomplete translation on '{page_key}'.")
                success = True
        except Exception as e:
            if not stop_event.is_set():
                msg = self.tr('Translation Failed.')
                if isinstance(e, MissingTranslatorParams):
                    msg += '\n' + str(e) + self.tr(' is required for ' + self.translator.name)
                create_error_dialog(e, msg, 'TranslationFailed')
        finally:
            if not success:
                for blk, (translation, emotion) in zip(page, previous):
                    blk.translation, blk.emotion_tag = translation, emotion
        return success

    def translatePage(self, imgtrans_proj: ProjImgTrans, page_key: str):
        self.imgtrans_proj = imgtrans_proj
        self.stop_event = stop_event = Event()

        def translate():
            if self._translate_page(imgtrans_proj.pages, page_key, stop_event):
                self.finish_translate_page.emit(page_key, stop_event)

        self.job = translate
        self.start()

    def requestStop(self):
        super().requestStop()
        queue = self.pipeline_pagekey_queue
        if queue is not None:
            queue.put(None)

    def runTranslatePipeline(self, imgtrans_proj: ProjImgTrans):
        self.imgtrans_proj = imgtrans_proj
        self.stop_event = Event()
        self.pipeline_pagekey_queue = Queue()
        self.translated_pages = set()
        self.job = self._run_translate_pipeline
        self.start()

    def _run_translate_pipeline(self):
        delay = self.translator.delay()
        next_request = 0.0
        while not self.stop_event.is_set():
            page_key = self.pipeline_pagekey_queue.get()
            if page_key is None or self.stop_event.wait(max(0.0, next_request - time.monotonic())):
                break
            if self._translate_page(self.imgtrans_proj.pages, page_key, self.stop_event):
                self.translated_pages.add(page_key)
                self.imgtrans_proj.update_page_progress(page_key, RunStatus.FIN_TRANSLATE)
                self.progress_changed.emit(len(self.translated_pages))
            next_request = time.monotonic() + delay


class ImgtransThread(QThread):

    update_detect_progress = Signal(int)
    update_ocr_progress = Signal(int)
    update_translate_progress = Signal(int)
    update_inpaint_progress = Signal(int)

    finish_blktrans_stage = Signal(str, int)
    finish_blktrans = Signal(int, list)
    unload_modules = Signal(list)

    num_pages = None
    detect_counter = 0
    ocr_counter = 0
    translate_counter = 0
    inpaint_counter = 0

    def __init__(self, 
                 textdetect_thread: TextDetectThread,
                 ocr_thread: OCRThread,
                 translate_thread: TranslateThread,
                 inpaint_thread: InpaintThread,
                 *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.textdetect_thread = textdetect_thread
        self.ocr_thread = ocr_thread
        self.translate_thread = translate_thread
        self.inpaint_thread = inpaint_thread
        self.job = None
        self.imgtrans_proj: ProjImgTrans = None
        self.stop_event = Event()
        self.translation_proxy = None
        self.active_job_id: str = None
        self.pages_to_process = None
        self.completed_page_indices = []

    @property
    def textdetector(self) -> TextDetectorBase:
        return self.textdetect_thread.textdetector

    @property
    def ocr(self) -> OCRBase:
        return self.ocr_thread.ocr
    
    @property
    def translator(self) -> BaseTranslator:
        return self.translate_thread.translator

    @property
    def inpainter(self) -> InpainterBase:
        return self.inpaint_thread.inpainter

    def runImgtransPipeline(self, imgtrans_proj: ProjImgTrans, pages_to_process=None, job_id: str = None):
        import uuid
        self.imgtrans_proj = imgtrans_proj
        self.pages_to_process = pages_to_process
        self.stop_event.clear()
        self.active_job_id = job_id or uuid.uuid4().hex
        self.completed_page_indices = []
        self.num_pages = None
        self.job = self._imgtrans_pipeline
        self.start()

    def requestStop(self):
        self.stop_event.set()
        proxy = self.translation_proxy
        if proxy is not None:
            proxy.cancel_session()
        self.translate_thread.requestStop()

    def runBlktransPipeline(self, blk_list: List[TextBlock], tgt_img: np.ndarray, mode: int, blk_ids: List[int], tgt_mask):
        self.active_job_id = None
        self.stop_event.clear()
        self.job = lambda : self._blktrans_pipeline(blk_list, tgt_img, mode, blk_ids, tgt_mask)
        self.start()

    def _blktrans_pipeline(self, blk_list: List[TextBlock], tgt_img: np.ndarray, mode: int, blk_ids: List[int], tgt_mask):
        if mode >= 0 and mode < 3:
            try:
                self._ocr_page(tgt_img, blk_list, "selection", split_textblk=True)
            except Exception as e:
                if not self.stop_event.is_set():
                    create_error_dialog(e, self.tr('OCR Failed.'), 'OCRFailed')
                return
            if self.stop_event.is_set():
                return
            self.finish_blktrans.emit(mode, blk_ids)

        if mode != 0 and mode < 3:
            # Luồng B (Mode 2): Direct single bubble passthrough for manual UI edits
            if len(blk_list) == 1 and hasattr(self.translate_thread.module, "translate_single"):
                blk = blk_list[0]
                src_txt = blk.get_text() if hasattr(blk, "get_text") else str(blk)
                if src_txt and src_txt.strip():
                    context_hints = None
                    try:
                        all_page_blks = self.imgtrans_proj.current_block_list() if self.imgtrans_proj else []
                        if blk_ids and len(blk_ids) > 0:
                            target_idx = blk_ids[0]
                            prev_txt = all_page_blks[target_idx - 1].get_text() if (0 < target_idx < len(all_page_blks)) else ""
                            next_txt = all_page_blks[target_idx + 1].get_text() if (target_idx + 1 < len(all_page_blks)) else ""
                            context_hints = {
                                "previous": prev_txt,
                                "next": next_txt,
                                "block_type": "DIALOGUE" if getattr(blk, "is_balloon", True) else "NARRATION",
                            }
                    except Exception:
                        pass
                    translation = self.translate_thread.module.translate_single(
                        src_txt, cfg_module.translate_source, cfg_module.translate_target, context_hints=context_hints
                    )
                    if self.stop_event.is_set():
                        return
                    blk.translation = translation
            else:
                self.translate_thread.module.translate_textblk_lst(blk_list)
            if self.stop_event.is_set():
                return
            self.finish_blktrans.emit(mode, blk_ids)
        if mode > 1:
            im_h, im_w = tgt_img.shape[:2]
            progress_prod = 100. / len(blk_list) if len(blk_list) > 0 else 0
            for ii, blk in enumerate(blk_list):
                if self.stop_event.is_set():
                    return
                xyxy = enlarge_window(blk.xyxy, im_w, im_h)
                xyxy = np.array(xyxy)
                x1, y1, x2, y2 = xyxy.astype(np.int64)
                blk.region_inpaint_dict = None
                if y2 - y1 > 2 and x2 - x1 > 2:
                    im = np.copy(tgt_img[y1: y2, x1: x2])
                    maskseg_method = get_maskseg_method()
                    inpaint_mask_array, ballon_mask, bub_dict = maskseg_method(im, mask=tgt_mask[y1: y2, x1: x2])
                    mask = self.post_process_mask(inpaint_mask_array)
                    if np.any(mask):
                        inpainted = self.inpaint_thread.run_inpaint(im, mask, stop_event=self.stop_event)
                        if self.stop_event.is_set():
                            return
                        blk.region_inpaint_dict = {'img': im, 'mask': mask, 'inpaint_rect': [x1, y1, x2, y2], 'inpainted': inpainted}
                    self.finish_blktrans_stage.emit('inpaint', int((ii+1) * progress_prod))
        self.finish_blktrans.emit(mode, blk_ids)

    def _imgtrans_pipeline(self):
        self.detect_counter = self.ocr_counter = self.translate_counter = self.inpaint_counter = 0
        proj = self.imgtrans_proj
        names = proj.pages if self.pages_to_process is None else dict.fromkeys(self.pages_to_process)
        page_indices = {name: proj.pagename2idx(name) for name in names}
        missing = [name for name, idx in page_indices.items() if idx < 0]
        if missing:
            raise ValueError("Unknown project pages: " + ", ".join(missing))
        self.num_pages = len(page_indices)
        job = (self.active_job_id or "")[:8]
        LOGGER.info(f"[JOB {job}] Processing {self.num_pages} pages.")

        enable_detect = cfg_module.enable_detect
        enable_ocr = cfg_module.enable_ocr
        enable_inpaint = cfg_module.enable_inpaint
        enable_translate = cfg_module.enable_translate
        stage_codes = (RunStatus.FIN_OCR if enable_ocr else 0) | (RunStatus.FIN_INPAINT if enable_inpaint else 0)
        if enable_ocr or enable_translate:
            stage_codes |= RunStatus.FIN_TRANSLATE
        if enable_detect:
            stage_codes = RunStatus.FIN_ALL
        translator = self.translator if enable_translate else None
        chapter_translate = getattr(translator, "translate_chapter_batch", None)
        parallel_translate = (translator is not None and chapter_translate is None
                              and not translator.low_vram_mode and not translator.is_computational_intensive())
        self.translate_thread.imgtrans_proj = proj
        proxy = None
        ready_pages = {}
        translated = set()

        if chapter_translate is not None:
            from modules.translators.translation_proxy import TranslationProxy
            proxy = TranslationProxy()
            proxy.start_session(list(page_indices.values()), {idx: name for name, idx in page_indices.items()})
            self.translation_proxy = proxy
        elif parallel_translate and not self.stop_event.is_set():
            self.translate_thread.runTranslatePipeline(proj)
        else:
            parallel_translate = False

        try:
            for name, idx in page_indices.items():
                if self.stop_event.is_set():
                    break
                proj.set_result_pending(name)
                proj.clear_page_progress(name, stage_codes)
                LOGGER.info(f"[JOB {job}] Processing page '{name}'.")
                stage_error = self.tr('Could not read page.')
                stage_type = 'PageReadFailed'
                try:
                    img = proj.read_img(name) if enable_detect or enable_ocr or enable_inpaint else None
                    blocks = proj.pages[name]
                    mask = None
                    if enable_detect:
                        stage_error, stage_type = self.tr('Text Detection Failed.'), 'TextDetectFailed'
                        mask, detected = self.textdetector.detect(img, proj)
                        if self.stop_event.is_set():
                            break
                        if pcfg.module.keep_exist_textlines:
                            detected = sort_regions(blocks + detected)
                            previous_mask = proj.load_mask_by_imgname(name)
                            if previous_mask is not None:
                                mask = previous_mask if mask is None else np.bitwise_or(mask, previous_mask)
                            previous_mask = None
                        if mask is None:
                            if detected:
                                raise ValueError(f"No detection mask for '{name}'.")
                            mask = np.zeros(img.shape[:2], dtype=np.uint8)
                        proj.save_mask(name, mask)
                        proj.pages[name] = blocks = detected
                        proj.update_page_progress(name, RunStatus.FIN_DET)
                        self.detect_counter += 1
                        self.update_detect_progress.emit(self.detect_counter)

                    if enable_ocr:
                        stage_error, stage_type = self.tr('OCR Failed.'), 'OCRFailed'
                        if self.stop_event.is_set():
                            break
                        if blocks:
                            blocks = self._ocr_page(img, blocks, name)
                            if self.stop_event.is_set():
                                break
                            if pcfg.restore_ocr_empty:
                                blocks, mask = self._restore_empty_ocr(name, img, blocks, mask, enable_inpaint)
                            proj.pages[name] = blocks
                        proj.update_page_progress(name, RunStatus.FIN_OCR)
                        self.ocr_counter += 1
                        self.update_ocr_progress.emit(self.ocr_counter)

                    if enable_inpaint:
                        stage_error, stage_type = self.tr('Inpainting Failed.'), 'InpaintFailed'
                        if self.stop_event.is_set():
                            break
                        if mask is None:
                            mask = proj.load_mask_by_imgname(name)
                        if mask is None and blocks:
                            raise ValueError(f"No inpainting mask for '{name}'.")
                        inpainted = self.inpaint_thread.run_inpaint(img, mask, blocks, stop_event=self.stop_event)
                        if self.stop_event.is_set():
                            break
                        if inpainted is None or inpainted.shape != img.shape:
                            raise ValueError(f"Invalid inpainting output for '{name}'.")
                        proj.save_inpainted(name, inpainted)
                        proj.update_page_progress(name, RunStatus.FIN_INPAINT)
                        self.inpaint_counter += 1
                        self.update_inpaint_progress.emit(self.inpaint_counter)
                except Exception as e:
                    if self.stop_event.is_set():
                        break
                    if proxy is not None:
                        proxy.mark_page_failed(idx, str(e))
                    create_error_dialog(e, stage_error, stage_type)
                    continue
                finally:
                    # Release page buffers before the next read or chapter translation.
                    img = mask = previous_mask = inpainted = None

                if self.stop_event.is_set():
                    break
                ready_pages[name] = []
                if proxy is not None:
                    dialogues = []
                    for block_id, block in enumerate(blocks, start=1):
                        text = block.get_text().strip()
                        if text:
                            ready_pages[name].append((block_id, block))
                            dialogues.append({
                                "id": block_id,
                                "text": text,
                                "reading_order": block_id,
                                "block_type": "DIALOGUE" if block.is_in_balloon() else "NARRATION",
                            })
                    proxy.mark_page_completed(idx, dialogues)
                elif parallel_translate:
                    self.translate_thread.pipeline_pagekey_queue.put(name)
                elif enable_translate:
                    if self.translate_thread._translate_page(proj.pages, name, self.stop_event):
                        self._finish_page_translation(name, translated)

            if proxy is not None and not self.stop_event.is_set():
                results = {}
                chapter_error = False
                if not proxy.is_empty():
                    try:
                        results = chapter_translate(proxy, src_lang=cfg_module.translate_source,
                                                    tgt_lang=cfg_module.translate_target)
                        if not isinstance(results, dict):
                            raise TypeError("Invalid chapter translation results.")
                    except Exception as e:
                        if self.stop_event.is_set():
                            return
                        results = {}
                        chapter_error = True
                        create_error_dialog(e, self.tr('Translation Failed.'), 'TranslationFailed')

                incomplete = []
                for name, expected in ready_pages.items():
                    if self.stop_event.is_set():
                        break
                    page_results = results.get(page_indices[name]) or {}
                    items = [page_results.get(d_id) or page_results.get(str(d_id)) for d_id, _ in expected]
                    if any(not item or not item.get("translation", "").strip() for item in items):
                        incomplete.append(name)
                        continue
                    for (_, blk), item in zip(expected, items):
                        blk.translation = item["translation"]
                        blk.emotion_tag = item.get("emotion_tag", "normal")
                    self._finish_page_translation(name, translated)

                if incomplete and not chapter_error:
                    error = ValueError("Incomplete chapter translation on " + ", ".join(incomplete))
                    create_error_dialog(error, self.tr('Translation Failed.'), 'TranslationFailed')
        finally:
            if parallel_translate:
                if self.stop_event.is_set():
                    self.translate_thread.requestStop()
                else:
                    self.translate_thread.pipeline_pagekey_queue.put(None)
                self.translate_thread.wait()
                translated = self.translate_thread.translated_pages
                self.translate_counter = len(translated)
                self.translate_thread.pipeline_pagekey_queue = None
            self.translation_proxy = None
            self.completed_page_indices = [idx for name, idx in page_indices.items()
                                           if name in ready_pages and (not enable_translate or name in translated)]

    def _ocr_page(self, img, blocks, name, **kwargs):
        ocr_blocks = list(blocks)
        previous_text = [blk.text for blk in blocks]
        success = False
        try:
            self.ocr.run_ocr(img, ocr_blocks, stop_event=self.stop_event, **kwargs)
            if len(ocr_blocks) != len(blocks):
                raise RuntimeError(f"OCR changed the number of text blocks on '{name}'.")
            success = not self.stop_event.is_set()
        finally:
            if not success:
                for blk, text in zip(blocks, previous_text):
                    blk.text = text
        return ocr_blocks

    def _restore_empty_ocr(self, name, img, blocks, mask, enable_inpaint):
        kept, removed = [], []
        for blk in blocks:
            (removed if text_is_empty(blk.get_text()) else kept).append(blk)
        if not removed:
            return blocks, mask

        if mask is None:
            mask = self.imgtrans_proj.load_mask_by_imgname(name)
        if mask is not None:
            inpainted = None if enable_inpaint else self.imgtrans_proj.load_inpainted_by_imgname(name)
            changed = False
            for blk in removed:
                blk_mask, xyxy = get_block_mask(blk.bounding_rect(), mask, blk.angle)
                if blk_mask is not None:
                    x1, y1, x2, y2 = xyxy
                    mask[y1:y2, x1:x2] = 0
                    if inpainted is not None:
                        points = np.where(blk_mask)
                        inpainted[y1:y2, x1:x2][points] = img[y1:y2, x1:x2][points]
                    changed = True
            if changed:
                if inpainted is not None:
                    self.imgtrans_proj.save_inpainted(name, inpainted)
                self.imgtrans_proj.save_mask(name, mask)
        return kept, mask

    def _finish_page_translation(self, name, translated):
        self.imgtrans_proj.update_page_progress(name, RunStatus.FIN_TRANSLATE)
        translated.add(name)
        self.translate_counter += 1
        self.update_translate_progress.emit(self.translate_counter)

    def run(self):
        job, self.job = self.job, None
        try:
            for thread in (self.textdetect_thread, self.ocr_thread, self.inpaint_thread, self.translate_thread):
                thread.wait()
            if job is not None and not self.stop_event.is_set():
                job()
        except Exception as e:
            if not self.stop_event.is_set():
                create_error_dialog(e, self.tr('Image Translation Failed.'), 'ImgtransFailed')


def unload_modules(self, module_names):
    model_deleted = False
    for module in module_names:
        module: BaseModule = getattr(self, module)
        if module is not None:
            model_deleted = module.unload_model() or model_deleted
    if model_deleted:
        soft_empty_cache()


class ModuleManager(QObject):
    imgtrans_proj: ProjImgTrans = None

    finish_translate_page = Signal(str)
    canvas_inpaint_finished = Signal(dict)

    imgtrans_pipeline_finished = Signal()
    imgtrans_pipeline_stopped = Signal()
    blktrans_pipeline_finished = Signal(int, list)
    page_trans_finished = Signal(int)

    run_canvas_inpaint = False
    pipeline_busy = False

    def __init__(self, 
                 imgtrans_proj: ProjImgTrans,
                 *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.imgtrans_proj = imgtrans_proj
        self._pending_module_changes = {}

    def setupThread(self, config_panel: ConfigPanel, imgtrans_progress_msgbox: ImgtransProgressMessageBox, ocr_postprocess: Callable = None, translate_preprocess: Callable = None, translate_postprocess: Callable = None):
        self.textdetect_thread = TextDetectThread()

        self.ocr_thread = OCRThread()
        
        self.translate_thread = TranslateThread()
        self.translate_thread.progress_changed.connect(self.on_update_translate_progress)
        self.translate_thread.finish_translate_page.connect(self.on_finish_translate_page)  

        self.inpaint_thread = InpaintThread()
        self.inpaint_thread.finish_inpaint.connect(self.on_finish_inpaint)

        self.progress_msgbox = imgtrans_progress_msgbox
        self.progress_msgbox.stop_clicked.connect(self.stopImgtransPipeline)

        self.imgtrans_thread = ImgtransThread(self.textdetect_thread, self.ocr_thread, self.translate_thread, self.inpaint_thread)
        self.imgtrans_thread.update_detect_progress.connect(self.on_update_detect_progress)
        self.imgtrans_thread.update_ocr_progress.connect(self.on_update_ocr_progress)
        self.imgtrans_thread.update_translate_progress.connect(self.on_update_translate_progress)
        self.imgtrans_thread.update_inpaint_progress.connect(self.on_update_inpaint_progress)
        self.imgtrans_thread.finish_blktrans_stage.connect(self.on_finish_blktrans_stage)
        self.imgtrans_thread.finish_blktrans.connect(self.on_finish_blktrans)
        self.imgtrans_thread.finished.connect(self.on_imgtrans_thread_finished)
        for thread in (self.textdetect_thread, self.ocr_thread, self.inpaint_thread, self.translate_thread):
            thread.finished.connect(self._start_pending_modules)

        self.translator_panel = translator_panel = config_panel.trans_config_panel        
        translator_params = merge_config_module_params(cfg_module.translator_params, GET_VALID_TRANSLATORS(), TRANSLATORS.get)
        translator_panel.addModulesParamWidgets(translator_params)
        translator_panel.translator_changed.connect(self.setTranslator)
        translator_panel.paramwidget_edited.connect(self.on_translatorparam_edited)
        translator_panel.translateByTextblockBox.checker_changed.connect(self.on_translatebyblock_checker_changed)
        translator_panel.translateByTextblockBox.checker.setChecked(cfg_module.translate_by_textblock)

        from modules.translators.hooks import chs2cht
        BaseTranslator.register_preprocess_hooks({'keyword_sub': translate_preprocess})
        BaseTranslator.register_postprocess_hooks({'chs2cht': chs2cht, 'keyword_sub': translate_postprocess})

        self.inpaint_panel = inpainter_panel = config_panel.inpaint_config_panel
        inpainter_params = merge_config_module_params(cfg_module.inpainter_params, GET_VALID_INPAINTERS(), INPAINTERS.get)
        inpainter_panel.addModulesParamWidgets(inpainter_params)
        inpainter_panel.paramwidget_edited.connect(self.on_inpainterparam_edited)
        inpainter_panel.inpainter_changed.connect(self.setInpainter)
        inpainter_panel.needInpaintChecker.checker_changed.connect(self.on_inpainter_checker_changed)
        inpainter_panel.needInpaintChecker.checker.setChecked(cfg_module.check_need_inpaint)

        self.textdetect_panel = textdetector_panel = config_panel.detect_config_panel
        textdetector_params = merge_config_module_params(cfg_module.textdetector_params, GET_VALID_TEXTDETECTORS(), TEXTDETECTORS.get)
        textdetector_panel.addModulesParamWidgets(textdetector_params)
        textdetector_panel.paramwidget_edited.connect(self.on_textdetectorparam_edited)
        textdetector_panel.detector_changed.connect(self.setTextDetector)

        self.ocr_panel = ocr_panel = config_panel.ocr_config_panel
        ocr_params = merge_config_module_params(cfg_module.ocr_params, GET_VALID_OCR(), OCR.get)
        ocr_panel.addModulesParamWidgets(ocr_params)
        ocr_panel.paramwidget_edited.connect(self.on_ocrparam_edited)
        ocr_panel.ocr_changed.connect(self.setOCR)
        OCRBase.register_postprocess_hooks(ocr_postprocess)

        config_panel.unload_models.connect(self.unload_all_models)


    def unload_all_models(self):
        if not self.workers_busy:
            self.inpaint_thread.close_worker()
            unload_modules(self, {'textdetector', 'inpainter', 'ocr', 'translator'})

    @property
    def translator(self) -> BaseTranslator:
        return self.translate_thread.translator

    @property
    def inpainter(self) -> InpainterBase:
        return self.inpaint_thread.inpainter

    @property
    def textdetector(self) -> TextDetectorBase:
        return self.textdetect_thread.textdetector

    @property
    def ocr(self) -> OCRBase:
        return self.ocr_thread.ocr

    @property
    def workers_busy(self):
        return self.pipeline_busy or any(thread.isRunning() for thread in
            (self.imgtrans_thread, self.textdetect_thread, self.ocr_thread, self.inpaint_thread, self.translate_thread))

    def translatePage(self, run_target: bool, page_key: str):
        if self.pipeline_busy or self.imgtrans_thread.isRunning():
            return
        if not run_target:
            self.translate_thread.requestStop()
        elif not self.translate_thread.isRunning():
            self.translate_thread.translatePage(self.imgtrans_proj, page_key)

    def inpainterBusy(self):
        return self.pipeline_busy or self.imgtrans_thread.isRunning() or self.inpaint_thread.isRunning()

    def inpaint(self, img: np.ndarray, mask: np.ndarray, img_key: str = None, inpaint_rect = None, **kwargs):
        if self.inpainterBusy():
            self.run_canvas_inpaint = False
            LOGGER.warning('Waiting for inpainting to finish')
            return
        self.inpaint_thread.inpaint(img, mask, img_key, inpaint_rect)

    def terminateRunningThread(self):
        self._pending_module_changes.clear()
        self.translate_thread.requestStop()
        self.inpaint_thread.requestStop()

    def close_inpaint_worker(self):
        self.inpaint_thread.close_worker()

    def runImgtransPipeline(self, pages_to_process=None):
        if self.pipeline_busy or self.imgtrans_thread.isRunning():
            return
        if self.imgtrans_proj.is_empty:
            LOGGER.info('proj file is empty, nothing to do')
            self.progress_msgbox.hide()
            return
        self.pipeline_busy = True
        self.translate_thread.requestStop()

        self.progress_msgbox.detect_bar.setVisible(cfg_module.enable_detect)
        self.progress_msgbox.ocr_bar.setVisible(cfg_module.enable_ocr)
        self.progress_msgbox.translate_bar.setVisible(cfg_module.enable_translate)
        self.progress_msgbox.inpaint_bar.setVisible(cfg_module.enable_inpaint)
        self.progress_msgbox.zero_progress()
        self.progress_msgbox.show()
        self.imgtrans_thread.runImgtransPipeline(self.imgtrans_proj, pages_to_process)
    
    def stopImgtransPipeline(self):
        """停止图像翻译流程"""
        LOGGER.info('Stopping image translation pipeline...')
        if self.imgtrans_thread.isRunning():
            self.imgtrans_thread.requestStop()

    def runBlktransPipeline(self, blk_list: List[TextBlock], tgt_img: np.ndarray, mode: int, blk_ids: List[int], tgt_mask):
        if self.pipeline_busy or self.imgtrans_thread.isRunning():
            return
        self.pipeline_busy = True
        self.translate_thread.requestStop()
        self.progress_msgbox.hide_all_bars()
        if mode >= 0 and mode < 3:
            self.progress_msgbox.ocr_bar.show()
        if mode >= 2:
            self.progress_msgbox.inpaint_bar.show()
        if mode != 0 and mode < 3:
            self.progress_msgbox.translate_bar.show()
        self.progress_msgbox.zero_progress()
        self.progress_msgbox.show()
        self.imgtrans_thread.runBlktransPipeline(blk_list, tgt_img, mode, blk_ids, tgt_mask)

    def on_finish_blktrans_stage(self, stage: str, progress: int):
        if stage == 'ocr':
            self.progress_msgbox.updateOCRProgress(progress)
        elif stage == 'translate':
            self.progress_msgbox.updateTranslateProgress(progress)
        elif stage == 'inpaint':
            self.progress_msgbox.updateInpaintProgress(progress)
        else:
            raise NotImplementedError(f'Unknown stage: {stage}')
        
    def on_finish_blktrans(self, mode: int, blk_ids: List):
        self.blktrans_pipeline_finished.emit(mode, blk_ids)

    def on_imgtrans_thread_finished(self):
        self.imgtrans_thread.wait()
        self.progress_msgbox.hide()
        thread = self.imgtrans_thread
        if thread.active_job_id is not None:
            for page_index in thread.completed_page_indices:
                self.page_trans_finished.emit(page_index)
            self.pipeline_busy = False
            if not thread.stop_event.is_set() and len(thread.completed_page_indices) == thread.num_pages:
                LOGGER.info(f"[JOB {thread.active_job_id[:8]}] Pipeline finished successfully.")
                self.imgtrans_pipeline_finished.emit()
            else:
                LOGGER.warning(f"[JOB {thread.active_job_id[:8]}] Pipeline ended with incomplete pages.")
                self.imgtrans_pipeline_stopped.emit()
        else:
            self.pipeline_busy = False
        self._start_pending_modules()

    def on_update_detect_progress(self, progress: int):
        if 'detect' in shared.pbar:
            shared.pbar['detect'].update(1)
        progress_pct = int(progress / max(1, self.imgtrans_thread.num_pages) * 100)
        self.progress_msgbox.updateDetectProgress(progress_pct)

    def on_update_ocr_progress(self, progress: int):
        if 'ocr' in shared.pbar:
            shared.pbar['ocr'].update(1)
        progress_pct = int(progress / max(1, self.imgtrans_thread.num_pages) * 100)
        self.progress_msgbox.updateOCRProgress(progress_pct)

    def on_update_translate_progress(self, progress: int):
        if 'translate' in shared.pbar:
            shared.pbar['translate'].update(1)
        progress_pct = int(progress / max(1, self.imgtrans_thread.num_pages) * 100)
        self.progress_msgbox.updateTranslateProgress(progress_pct)

    def on_update_inpaint_progress(self, progress: int):
        if 'inpaint' in shared.pbar:
            shared.pbar['inpaint'].update(1)
        progress_pct = int(progress / max(1, self.imgtrans_thread.num_pages) * 100)
        self.progress_msgbox.updateInpaintProgress(progress_pct)

    def _queue_module_change(self, thread, setter, name):
        self._pending_module_changes[thread] = (setter, name)
        self._start_pending_modules()

    def _start_pending_modules(self):
        if self.pipeline_busy or self.imgtrans_thread.isRunning():
            return
        for thread, (setter, name) in list(self._pending_module_changes.items()):
            if not thread.isRunning():
                del self._pending_module_changes[thread]
                setter(name)

    def setTranslator(self, translator: str = None):
        if not self.pipeline_busy and self.translate_thread.isRunning():
            self.translate_thread.requestStop()
        self._queue_module_change(self.translate_thread, self.translate_thread.setTranslator,
                                  cfg_module.translator if translator is None else translator)

    def setInpainter(self, inpainter: str = None):
        self._queue_module_change(self.inpaint_thread, self.inpaint_thread.setInpainter,
                                  cfg_module.inpainter if inpainter is None else inpainter)

    def setTextDetector(self, textdetector: str = None):
        self._queue_module_change(self.textdetect_thread, self.textdetect_thread.setTextDetector,
                                  cfg_module.textdetector if textdetector is None else textdetector)

    def setOCR(self, ocr: str = None):
        self._queue_module_change(self.ocr_thread, self.ocr_thread.setOCR,
                                  cfg_module.ocr if ocr is None else ocr)

    def on_finish_translate_page(self, page_key: str, stop_event: Event):
        if stop_event is self.translate_thread.stop_event and not stop_event.is_set():
            self.finish_translate_page.emit(page_key)

    def on_finish_inpaint(self, inpaint_dict: dict):
        if self.run_canvas_inpaint:
            self.canvas_inpaint_finished.emit(inpaint_dict)
            self.run_canvas_inpaint = False

    def canvas_inpaint(self, inpaint_dict):
        self.run_canvas_inpaint = True
        self.inpaint(**inpaint_dict)
    
    def on_translatorparam_edited(self, param_key: str, param_content: dict):
        if self.translator is not None:
            self.updateModuleSetupParam(self.translator, param_key, param_content)
            cfg_module.translator_params[self.translator.name] = self.translator.params
            save_config()  # module params live in dicts, so persist explicitly

    def on_inpainterparam_edited(self, param_key: str, param_content: dict):
        if self.inpainter is not None:
            self.updateModuleSetupParam(self.inpainter, param_key, param_content)
            cfg_module.inpainter_params[self.inpainter.name] = self.inpainter.params
            save_config()

    def on_textdetectorparam_edited(self, param_key: str, param_content: dict):
        if self.textdetector is not None:
            self.updateModuleSetupParam(self.textdetector, param_key, param_content)
            cfg_module.textdetector_params[self.textdetector.name] = self.textdetector.params
            save_config()

    def on_ocrparam_edited(self, param_key: str, param_content: dict):
        if self.ocr is not None:
            self.updateModuleSetupParam(self.ocr, param_key, param_content)
            cfg_module.ocr_params[self.ocr.name] = self.ocr.params
            save_config()

    def updateModuleSetupParam(self, 
                               module: Union[InpainterBase, BaseTranslator],
                               param_key: str, param_content: dict):
            
        if param_content.get('flush', False):
            param_widget: ParamComboBox = param_content['widget']
            param_widget.blockSignals(True)
            current_item = param_widget.currentText()
            param_widget.clear()
            param_widget.addItems(module.flush(param_key))
            param_widget.setCurrentText(current_item)
            param_widget.blockSignals(False)
        elif param_content.get('select_path', False):
            dialog = QFileDialog()
            f = module.params[param_key].get('path_filter', None)
            p = dialog.getOpenFileUrl(self.parent(), filter=f)[0].toLocalFile()
            if osp.exists(p):
                param_widget: ParamComboBox = param_content['widget']
                param_widget.setCurrentText(p)
        else:
            module.updateParam(param_key, param_content['content'])

    def handle_page_changed(self):
        if not self.imgtrans_thread.isRunning():
            if self.inpaint_thread.inpainting:
                self.run_canvas_inpaint = False

    def on_inpainter_checker_changed(self, is_checked: bool):
        cfg_module.check_need_inpaint = is_checked
        InpainterBase.check_need_inpaint = is_checked

    def on_translatebyblock_checker_changed(self, is_checked: bool):
        cfg_module.translate_by_textblock = is_checked
        BaseTranslator.translate_by_textblock = is_checked
