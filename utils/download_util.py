import os
import errno
import traceback
import re
import shutil
import os.path as osp
from typing import List, Union, Optional
import hashlib
from dataclasses import dataclass
import tempfile
from urllib.request import Request, urlopen

import requests
from tqdm import tqdm
from py7zr import pack_7zarchive, unpack_7zarchive

from . import shared
from .logger import logger as LOGGER

shutil.register_archive_format('7zip', pack_7zarchive, description='7zip archive')
shutil.register_unpack_format('7zip', ['.7z'], unpack_7zarchive)

READ_DATA_CHUNK = 128 * 1024

def calculate_sha256(filename):
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(blksize), b""):
            hash_sha256.update(chunk)

    return hash_sha256.hexdigest().lower()


def sizeof_fmt(size, suffix='B'):
    """Get human readable file size.

    Args:
        size (int): File size.
        suffix (str): Suffix. Default: 'B'.

    Return:
        str: Formatted file size.
    """
    for unit in ['', 'K', 'M', 'G', 'T', 'P', 'E', 'Z']:
        if abs(size) < 1024.0:
            return f'{size:3.1f} {unit}{suffix}'
        size /= 1024.0
    return f'{size:3.1f} Y{suffix}'


def download_file_from_google_drive(file_id, save_path, sha256=None):
    url = 'https://docs.google.com/uc?export=download'
    params = {'id': file_id, 'confirm': 't'}
    with requests.Session() as session:
        with session.get(url, params=params, stream=True, timeout=30) as response:
            response.raise_for_status()
            token = get_confirm_token(response)
            if not token:
                save_response_content(response, save_path, hash_prefix=sha256)
                return
        params['confirm'] = token
        with session.get(url, params=params, stream=True, timeout=30) as response:
            response.raise_for_status()
            save_response_content(response, save_path, hash_prefix=sha256)


def get_confirm_token(response):
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            return value
    return None


def _save_download(chunks, destination, file_size, hash_prefix, progress):
    def write(output):
        sha256 = hashlib.sha256() if hash_prefix else None
        with tqdm(total=file_size, disable=not progress, unit="B", unit_scale=True, unit_divisor=1024) as pbar:
            for chunk in chunks:
                if chunk:
                    output.write(chunk)
                    if sha256 is not None:
                        sha256.update(chunk)
                    pbar.update(len(chunk))
        if sha256 is not None:
            digest = sha256.hexdigest()
            if not digest.startswith(hash_prefix.lower()):
                raise ValueError(f'Invalid SHA-256 for {destination} (expected {hash_prefix}, got {digest})')

    shared.atomic_write(osp.expanduser(destination), write)


def save_response_content(response, destination, file_size=None, chunk_size=32768, hash_prefix=None):
    length = response.headers.get("Content-Length")
    if file_size is None and length is not None:
        file_size = int(length)
    _save_download(response.iter_content(chunk_size), destination, file_size, hash_prefix, True)


def download_url_to_file(
    url: str,
    dst: str,
    hash_prefix: Optional[str] = None,
    progress: bool = True
) -> None:
    """Download atomically, with optional SHA-256 prefix verification."""
    req = Request(url, headers={"User-Agent": "torch.hub"})
    with urlopen(req, timeout=30) as response:
        length = response.headers.get("Content-Length")
        _save_download(iter(lambda: response.read(READ_DATA_CHUNK), b""), dst,
                       int(length) if length is not None else None, hash_prefix, progress)


def check_local_file(local_file: str, sha256_precal: str = None, cache_hash: bool = False, force_hash: bool = False):

    file_exists = osp.isfile(local_file)
    valid_hash, sha256_calculated = True, sha256_precal

    if file_exists and sha256_precal is not None and (force_hash or shared.check_local_file_hash):
        sha256_precal = sha256_precal.lower()
        if cache_hash and shared.cache_data is None:
            shared.load_cache()
        if not force_hash and cache_hash and shared.cache_data and shared.cache_data.get(local_file, '').lower() == sha256_precal:
            pass
        else:
            sha256_calculated = calculate_sha256(local_file).lower()
            if sha256_calculated != sha256_precal:
                valid_hash = False
            if cache_hash:
                if shared.cache_data is None:
                    shared.cache_data = {}
                shared.cache_data[local_file] = sha256_calculated
                shared.CACHE_UPDATED = True
    
    return file_exists, valid_hash, sha256_calculated


def get_filename_from_url(url: str, default: str = '') -> str:
    m = re.search(r'/([^/?]+)[^/]*$', url)
    if m:
        return m.group(1)
    return default


@dataclass
class DownloadContext:
    downloading_file: str = None
    src_url: str = None
    save_path: str = None


    def clear(self):
        self.downloading_file = None
        self.src_url = None
        self.save_path = None


DOWNLOAD_CONTEXT = DownloadContext()


def try_download_files(url: str, 
                        files: List[str], 
                        save_files = List[str], 
                        sha256_pre_calculated: List[str] = None, 
                        concatenate_url_filename: int = 0,
                        cache_hash: bool = False,
                        download_method: str = '',
                        gdrive_file_id: str = None,
                        force_hash: bool = False):

    all_successful = True
    
    for file, savep, sha256_precal in zip(files, save_files, sha256_pre_calculated):
        if concatenate_url_filename == 1:
            download_url = url + file
        elif concatenate_url_filename == 2:
            download_url = url + osp.basename(file)
        else:
            download_url = url

        try:
            if sha256_precal is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", sha256_precal):
                raise ValueError(f'Invalid expected SHA-256 for {savep}')
            os.makedirs(osp.dirname(savep) or ".", exist_ok=True)
            file_exists, valid_hash, calculated = check_local_file(
                savep, sha256_precal, cache_hash=cache_hash, force_hash=force_hash,
            )
            if file_exists and valid_hash:
                continue
            if file_exists:
                LOGGER.warning(f'SHA-256 mismatch for {savep} ({calculated}), downloading again.')

            LOGGER.info(f'downloading {savep} from {download_url} ...')
            if gdrive_file_id is not None:
                download_file_from_google_drive(gdrive_file_id, savep, sha256_precal)
            else:
                download_url_to_file(download_url, savep, hash_prefix=sha256_precal)

        except Exception:
            all_successful = False
            LOGGER.error(traceback.format_exc())
            LOGGER.error(f'Failed downloading {file} from {download_url}, please manually save it to {savep}')

    return all_successful


def download_and_check_files(url: str, 
                        files: Union[str, List], 
                        save_files = None, 
                        sha256_pre_calculated: Union[str, List] = None, 
                        concatenate_url_filename: int = 0, 
                        archived_files: List = None, 
                        archive_sha256_pre_calculated: Union[str, List] = None,
                        save_dir: str = None,
                        download_method: str = 'torch_hub',
                        gdrive_file_id: str = None):
        
    def _wrap_up_checkinputs(files: Union[str, List], save_files: Union[str, List] = None, sha256_pre_calculated: Union[str, List] = None, save_dir: str = None):
        '''
        ensure they're lists with equal length
        '''
        if not isinstance(files, List):
            files = [files]
        if not isinstance(sha256_pre_calculated, List):
            if sha256_pre_calculated is None:
                sha256_pre_calculated = [None] * len(files)
            else:
                sha256_pre_calculated = [sha256_pre_calculated]
        if save_files is None:
            save_files = files
        elif not isinstance(save_files, List):
            save_files = [save_files]

        assert len(files) == len(sha256_pre_calculated) == len(save_files)

        if save_dir is not None:
            _save_files = []
            for savep in save_files:
                _save_files.append(osp.join(save_dir, savep))
            save_files = _save_files

        return files, save_files, sha256_pre_calculated

    def _all_valid(save_files: List[str] = None, sha256_pre_calculated: List[str] = None,):
        for savep, sha256_precal in zip(save_files, sha256_pre_calculated):
            file_exists, valid_hash, sha256_calculated = check_local_file(savep, sha256_precal, cache_hash=True)
            if not file_exists or not valid_hash:
                return False
        return True
    
        
    files, save_files, sha256_pre_calculated = _wrap_up_checkinputs(files, save_files, sha256_pre_calculated, save_dir)

    if archived_files is None:
        return try_download_files(url, files, save_files, sha256_pre_calculated, concatenate_url_filename, cache_hash=True, download_method=download_method, gdrive_file_id=gdrive_file_id)

    if _all_valid(save_files, sha256_pre_calculated):
        return True

    if isinstance(archived_files, str):
        archived_files = [archived_files]

    archives = [osp.join(shared.cache_dir, name) for name in archived_files]
    _, _, archive_hashes = _wrap_up_checkinputs(archived_files, archives, archive_sha256_pre_calculated)
    if not try_download_files(url, archived_files, archives, archive_hashes, concatenate_url_filename,
                              download_method=download_method, gdrive_file_id=gdrive_file_id, force_hash=True):
        return False

    archive = archives[0]  # Only single-volume archives are supported.
    try:
        with tempfile.TemporaryDirectory(dir=shared.cache_dir, prefix='extract-') as extract_dir:
            LOGGER.info(f'Extracting {archive} ...')
            shutil.unpack_archive(archive, extract_dir)
            members = [osp.join(extract_dir, file) for file in files]
            extract_root = osp.realpath(extract_dir)
            for member, expected_hash in zip(members, sha256_pre_calculated):
                if osp.islink(member) or osp.commonpath((extract_root, osp.realpath(member))) != extract_root:
                    raise ValueError(f'Invalid archive member path: {member}')
                exists, matches, calculated = check_local_file(member, expected_hash, force_hash=True)
                if not exists or not matches:
                    raise ValueError(f'Missing or invalid archive member {member} (SHA-256 {calculated})')

            for member, savep in zip(members, save_files):
                os.makedirs(osp.dirname(savep) or ".", exist_ok=True)
                try:
                    os.replace(member, savep)
                except OSError as e:
                    if e.errno != errno.EXDEV:
                        raise
                    with open(member, 'rb') as source:
                        shared.atomic_write(savep, lambda output: shutil.copyfileobj(source, output))
    except Exception:
        LOGGER.exception(f'Failed to install files from {archive}')
        return False

    for path in archives:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError:
            LOGGER.warning(f'Could not remove downloaded archive {path}')
    return True
