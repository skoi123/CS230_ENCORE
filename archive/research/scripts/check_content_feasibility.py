"""Bounded training-only audio/lyric feasibility audit; does not change the cohort.

Optional packages (installed locally):
python -m pip install --target .runtime_deps --no-deps soundfile langdetect
Run: python scripts/check_content_feasibility.py
"""
import concurrent.futures
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.runtime_deps'))
import soundfile as sf
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from prepare_data import sha256

OUT = ROOT / 'reports' / 'content_feasibility'
CACHE = ROOT / 'data' / 'audio_feasibility'
SEED = 230
MAX_BYTES = 2 * 1024 * 1024


def sample_strata(frame, per_cell, seed=SEED):
    """Fixed balanced sample, at most one recording per artist across cells."""
    selected, used = [], set()
    for _, group in frame.groupby('stratum', sort=True):
        group = group.sort_values('track_id').sample(frac=1, random_state=seed)
        rows = []
        for index, row in group.iterrows():
            if row.artist_id not in used:
                rows.append(index)
                used.add(row.artist_id)
            if len(rows) == per_cell:
                break
        selected.append(group.loc[rows])
    return pd.concat(selected).sort_values(['stratum', 'track_id']).reset_index(drop=True)


def inspect_preview(row):
    start = time.perf_counter()
    result = {k: row[k] for k in ['track_id', 'artist_id', 'stratum']}
    result.update({'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'http_status': None,
                   'download_ok': False, 'decode_ok': False, 'cache_hit': False, 'error': ''})
    cache = CACHE / (row['track_id'] + '.mp3')
    try:
        if urlsplit(row['preview_url']).hostname != 'p.scdn.co':
            raise ValueError('Unexpected preview hostname; not requested')
        if cache.exists():
            data = cache.read_bytes()
            result['cache_hit'] = True
            result['http_status'] = None  # Cached bytes do not establish a new HTTP success.
            result['content_type'] = 'cached_previous_download'
        else:
            with requests.get(row['preview_url'], stream=True, timeout=(5, 12)) as response:
                result['http_status'] = response.status_code
                result['content_type'] = response.headers.get('Content-Type', '')
                response.raise_for_status()
                pieces, total = [], 0
                for piece in response.iter_content(65536):
                    total += len(piece)
                    if total > MAX_BYTES:
                        raise ValueError('Download exceeds 2 MiB feasibility cap')
                    pieces.append(piece)
                data = b''.join(pieces)
        result['bytes'] = len(data)
        result['download_ok'] = bool(data)
        result['audio_file_sha256'] = hashlib.sha256(data).hexdigest()
        info = sf.info(io.BytesIO(data))
        result.update({'duration_seconds': info.duration, 'sample_rate': info.samplerate, 'channels': info.channels, 'format': info.format})
        if not (0 < info.duration <= 65 and 0 < info.samplerate <= 192000 and 0 < info.channels <= 8):
            raise ValueError('Unexpected audio metadata; not decoding')
        samples, rate = sf.read(io.BytesIO(data), dtype='float32', always_2d=True)
        if not np.isfinite(samples).all():
            raise ValueError('Nonfinite audio samples')
        result.update({'decode_ok': True, 'decoded_frames': len(samples),
            'decoded_pcm_sha256': hashlib.sha256(samples.tobytes()).hexdigest(),
            'rms_amplitude': float(np.sqrt(np.mean(samples.astype(np.float64)**2))),
            'peak_amplitude': float(np.abs(samples).max())})
        if not cache.exists(): cache.write_bytes(data)
    except (requests.RequestException, ValueError, RuntimeError, OSError) as exc:
        result['error'] = type(exc).__name__ + ': ' + str(exc)[:240]
    result['elapsed_seconds'] = time.perf_counter()-start
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'data/processed/single_artist_tracks.csv.gz'
    provenance = json.loads((ROOT / 'data/processed/preparation_metadata.json').read_text())
    if sha256(path) != provenance['processed_table_sha256']:
        raise ValueError('Prepared table changed')
    columns = ['track_id', 'artist_id', 'split', 'popularity', 'log1p_followers', 'preview_url',
               'has_lyric_text', 'lyrics_clean', 'lyric_words', 'lyric_characters', 'lyrics_status']
    chunks = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=10000):
        chunks.append(chunk.loc[chunk.split.eq('train')].copy())
    train = pd.concat(chunks, ignore_index=True).reset_index(drop=True)
    train['popularity_bin'] = pd.qcut(train.popularity, q=5, labels=False, duplicates='drop')
    train['follower_bin'] = pd.qcut(train.log1p_followers, q=3, labels=False, duplicates='drop')
    train['stratum'] = 'pop' + train.popularity_bin.astype(str) + '_followers' + train.follower_bin.astype(str)
    preview = sample_strata(train, 4)
    preview[['track_id', 'artist_id', 'stratum', 'preview_url']].to_csv(OUT / 'preview_sample.csv', index=False)
    print(f'Checking {len(preview)} preview URLs across {preview.stratum.nunique()} training strata...', flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(inspect_preview, row) for row in preview.to_dict(orient='records')]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            if len(results) % 10 == 0:
                print(f'Preview checks: {len(results)}/{len(preview)}; decoded {sum(r["decode_ok"] for r in results)}', flush=True)
    audio_results = pd.DataFrame(results).sort_values('track_id')
    audio_results.to_csv(OUT / 'preview_results.csv', index=False)

    print('Inspecting training lyrics and estimating sample languages...', flush=True)
    text = train.lyrics_clean.fillna('')
    flags = train[['track_id', 'artist_id', 'has_lyric_text', 'lyric_words', 'lyric_characters']].copy()
    flags['short_text_under_20_words'] = train.has_lyric_text & train.lyric_words.lt(20)
    flags['very_long_text_over_5000_words'] = train.has_lyric_text & train.lyric_words.gt(5000)
    flags['replacement_character'] = text.str.contains('\ufffd', regex=False)
    flags['html_tag'] = text.str.contains(r'<(?:div|p|br|span|a|script)\b', case=False, regex=True)
    flags['url_in_text'] = text.str.contains(r'https?://', regex=True)
    flags['genius_boilerplate_marker'] = text.str.contains(r'(?im)^\s*(?:\d+\s+)?(?:contributors?|embed|you might also like)\s*$', regex=True)
    flags['translation_or_romanization_marker'] = text.str.contains(r'english translation|romanized|romanization', case=False, regex=True)
    flags['ends_with_ellipsis'] = text.str.rstrip().str.endswith(('...', '…'))
    flag_columns = list(flags.columns[5:])
    flags.to_csv(OUT / 'training_lyric_quality_flags.csv', index=False)
    language_sample = sample_strata(train.loc[train.has_lyric_text & train.lyric_words.ge(20)], 10)
    DetectorFactory.seed = SEED
    language_rows = []
    for row in language_sample.to_dict(orient='records'):
        result = {k: row[k] for k in ['track_id', 'artist_id', 'stratum', 'lyric_words', 'lyric_characters']}
        try:
            # Strip section labels, which are often English even in other languages.
            text = re.sub(r'(?m)^\s*\[[^\]\n]{1,100}\]\s*$', '', row['lyrics_clean'])[:5000]
            languages = detect_langs(text)
            result.update({'estimated_language': languages[0].lang,
                'detector_score': float(languages[0].prob), 'candidate_languages': '; '.join(str(x) for x in languages)})
        except LangDetectException as exc:
            result.update({'estimated_language': 'unknown', 'detector_score': None, 'candidate_languages': str(exc)})
        language_rows.append(result)
    language_results = pd.DataFrame(language_rows)
    language_results.to_csv(OUT / 'lyric_language_sample.csv', index=False)
    good_audio = audio_results.loc[audio_results.decode_ok]
    normalized = train.loc[train.has_lyric_text & train.lyric_words.ge(20), 'lyrics_clean'].str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
    repeated = normalized.duplicated(keep=False)
    summary = {
        'scope': 'Training only; balanced samples across five popularity and three follower quantile bins; maximum one track per artist in each sample.',
        'manifest_sha256': provenance['manifest_sha256'], 'script_sha256': sha256(Path(__file__)),
        'preview_sample_size': len(preview), 'preview_decoded': int(audio_results.decode_ok.sum()),
        'preview_http_status_counts': audio_results.http_status.value_counts(dropna=False).astype(int).to_dict(),
        'preview_cache_hits': int(audio_results.cache_hit.sum()),
        'preview_duration_seconds': good_audio.duration_seconds.describe().to_dict() if len(good_audio) else {},
        'preview_sample_rate_counts': good_audio.sample_rate.value_counts().astype(int).to_dict() if len(good_audio) else {},
        'preview_silent_or_nearly_silent': int(good_audio.rms_amplitude.lt(1e-5).sum()) if len(good_audio) else None,
        'preview_duplicate_file_hashes_in_sample': int(good_audio.audio_file_sha256.duplicated().sum()) if len(good_audio) else None,
        'preview_total_cached_bytes': int(sum(p.stat().st_size for p in CACHE.glob('*.mp3'))),
        'training_lyric_status_counts': train.lyrics_status.value_counts().to_dict(),
        'training_lyric_quality_flags': {c: int(flags[c].sum()) for c in flag_columns},
        'training_texts_with_20_or_more_words': len(normalized),
        'training_tracks_in_repeated_normalized_lyric_groups': int(repeated.sum()),
        'language_sample_size': len(language_results),
        'sample_estimated_language_counts': language_results.estimated_language.value_counts().to_dict(),
        'sample_detector_score_under_0_8': int(language_results.detector_score.lt(0.8).sum()),
        'limitations': ['Small stratified samples do not establish whole-dataset audio availability or language prevalence.', 'Language estimates and detector scores are heuristic and not calibrated probabilities; lyric quality is not certified.', 'Quality flags identify review candidates, not confirmed errors; no tracks are excluded by this audit.', 'Repeated lyrics can be legitimate covers/versions and do not prove identical audio.', 'No complete audio download, MERT extraction, or lyric embedding extraction was performed.'],
        'dependencies': {'soundfile': sf.__version__, 'libsndfile': sf.__libsndfile_version__, 'language_detector': 'langdetect 1.0.9', 'requests': requests.__version__},
    }
    # JSON keys from HTTP status counts need strings; no missing status on initial run.
    summary['preview_http_status_counts'] = {str(k): v for k, v in summary['preview_http_status_counts'].items()}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
