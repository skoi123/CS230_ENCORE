"""Shared development-only inputs and label-independent grouped size subsets."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from train_metadata_baselines import load_development
from content_utils import mask_unavailable
from prepare_data import sha256
ROOT=Path(__file__).resolve().parents[1]


def load_content_development():
    train,val,provenance=load_development();frame=pd.concat([train,val],ignore_index=True)
    prep=provenance['model_inputs'];source=ROOT/prep['precomputed_audio_source']
    if sha256(source)!=provenance['provenance']['source_sha256'][str(source.relative_to(ROOT))]:
        raise ValueError('Original audio summaries changed')
    cols=['track_id','album_id','has_audio_features','has_lyric_features']+prep['spotify_descriptors']+prep['precomputed_lyric_features']
    content=pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz',usecols=cols)
    content=content.loc[content.track_id.isin(frame.track_id)].rename(columns={c:'spotify__'+c for c in prep['spotify_descriptors']})
    audio_cols=prep['precomputed_audio_columns']
    audio=pd.read_csv(source,usecols=['track_id']+audio_cols,dtype={c:np.float32 for c in audio_cols})
    audio=audio.loc[audio.track_id.isin(frame.track_id)].rename(columns={c:'audio__'+c for c in audio_cols})
    content=content.merge(audio,on='track_id',how='left',validate='one_to_one')
    content=mask_unavailable(content,['audio__'+c for c in audio_cols],prep['precomputed_lyric_features'])
    frame=frame.merge(content,on='track_id',how='left',validate='one_to_one')
    numeric=['spotify__'+c for c in prep['spotify_descriptors']]+['audio__'+c for c in audio_cols]+prep['precomputed_lyric_features']
    return frame,numeric,provenance


def nested_group_masks(frame,fractions=(.25,.5,1.),seed=230):
    if not frame.split.isin(['train','validation']).all():raise ValueError('Development only')
    if frame.groupby('split_group_id').split.nunique().max()!=1:raise ValueError('Split group crosses partitions')
    train=frame.split.eq('train').to_numpy();groups=frame.loc[train,'split_group_id'].unique().tolist()
    groups.sort(key=lambda g:hashlib.sha256((f'learning-size-{seed}:'+str(g)).encode()).hexdigest())
    return {fraction:train&frame.split_group_id.isin(groups[:round(len(groups)*fraction)]).to_numpy() for fraction in fractions}
