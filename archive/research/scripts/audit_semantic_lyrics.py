"""Label-free development lyric review and private semantic-text manifest.

No cohort changes, test rows, or lyric excerpts in public summary artifacts.
"""
import gzip
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from prepare_data import sha256
ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'data/processed/single_artist_tracks.csv.gz'
    prep=json.loads((ROOT/'data/processed/preparation_metadata.json').read_text())
    if sha256(source)!=prep['processed_table_sha256']:raise ValueError('Cohort changed')
    columns=['track_id','artist_id','album_id','split','track_name','artist_name','has_lyric_text','lyrics_clean','lyric_words']
    frame=pd.read_csv(source,usecols=columns);frame=frame.loc[frame.split.ne('test')].sort_values(['split','track_id'])
    # Match original head order: all training then all validation, each sorted by ID.
    frame=pd.concat([frame.loc[frame.split.eq('train')],frame.loc[frame.split.eq('validation')]],ignore_index=True)
    text=frame.lyrics_clean.fillna('').astype(str).str.replace(r'\s+',' ',regex=True).str.strip()
    available=frame.has_lyric_text.to_numpy()&text.ne('').to_numpy()
    normalized=text.str.casefold()
    hashes=normalized.map(lambda t:hashlib.sha256(t.encode()).hexdigest())
    frame['text_sha256']=hashes;frame['semantic_available']=available
    train=frame.split.eq('train');valid=frame.split.eq('validation')
    titles=frame.track_name.fillna('').str.casefold().str.replace(r'\s+',' ',regex=True).str.strip()
    training_groups=frame.loc[train&available].assign(title=titles[train&available]).groupby('text_sha256').agg(tracks=('track_id','size'),artists=('artist_id','nunique'),titles=('title','nunique'))
    high_diversity=set(training_groups.index[training_groups.titles.ge(5)])
    known=set(hashes[train&available])
    frame['text_seen_in_training']=hashes.isin(known)&available
    frame['many_training_titles_flag']=hashes.isin(high_diversity)&available
    frame['short_text_flag']=frame.lyric_words.lt(20)&available
    frame['very_long_text_flag']=frame.lyric_words.gt(5000)&available
    frame['very_short_character_flag']=text.str.count(r'[^\W\d_]').lt(80)&available
    frame['very_long_character_flag']=text.str.len().gt(40000)&available
    frame['replacement_character_flag']=text.str.contains('\ufffd',regex=False)&available
    frame['chapter_title_flag']=titles.str.contains(r'\b(?:chapter|chapitre|kapitel|cap[ií]tulo|audiobook|h[oö]rbuch)\b',regex=True)&available
    frame['markup_or_url_flag']=text.str.contains(r'https?://|<[^>]+>',regex=True)&available
    flags=['many_training_titles_flag','very_short_character_flag','very_long_character_flag','replacement_character_flag','chapter_title_flag','markup_or_url_flag']
    frame['low_risk_text']=available&~frame[flags].any(axis=1)
    out=ROOT/'data/processed/semantic_lyrics_v1';out.mkdir(exist_ok=True)
    frame.drop(columns=['lyrics_clean']).to_csv(out/'quality_by_track.csv.gz',index=False)
    records=[]
    for index,row in frame.iterrows():
        if row.semantic_available:records.append({'track_id':row.track_id,'text_sha256':row.text_sha256,
            'encoding_sha256':hashlib.sha256(text.iloc[index].encode()).hexdigest(),'text':text.iloc[index]})
    with gzip.open(out/'texts.jsonl.gz','wt',encoding='utf-8') as f:
        for row in records:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    # Hash-based training-only review sample; flags are not labels of confirmed errors.
    eligible=frame.loc[train&available].copy();eligible['selection_hash']=eligible.track_id.map(lambda x:hashlib.sha256(('semantic-review-230:'+x).encode()).hexdigest())
    sample=pd.concat([eligible.loc[eligible[flags].any(axis=1)].sort_values('selection_hash').head(30),
                      eligible.loc[~eligible[flags].any(axis=1)].sort_values('selection_hash').head(30)]).drop_duplicates('track_id')
    sample['text_excerpt']=text.loc[sample.index].str.slice(0,500)
    sample.drop(columns=['lyrics_clean']).to_csv(out/'private_review_sample.csv',index=False)
    summary={'scope':'Development texts only; no targets; training-defined title-diversity flag; no changes to locked cohort.',
        'split_manifest_sha256':prep['manifest_sha256'],'text_manifest_sha256':sha256(out/'texts.jsonl.gz'),
        'available':int(available.sum()),'unique_available_normalized_texts':int(hashes[available].nunique()),
        'by_split':{},'policy':'Encode every existing usable nonblank raw text. Risk flags define prespecified sensitivity subsets, not certified errors or automatic cohort deletion.',
        'low_risk_rule':'Available, >=80 Unicode letters and <=40000 characters, no replacement/URL/HTML, no chapter-like title, no hash mapping to >=5 distinct training titles. Whitespace word counts are diagnostic only, to avoid treating unspaced languages as missing.',
        'private_review_sample_tracks':len(sample),'language':'Multilingual population; prior 150-text training detector sample is heuristic. No language filter.',
        'main_feature_policy':'Conservative branch masks flagged text as unavailable without removing tracks. Broad-text ablation encodes every present text. Controls receive both availability flags; rules fixed before predictive results.',
        'manual_review':'Training-only review confirmed obvious lyric/title mismatches among flags. Flags also cover legitimate texts; low-risk is not certified alignment.',
        'test_scored':False}
    for split in ['train','validation']:
        part=frame.loc[frame.split.eq(split)]
        summary['by_split'][split]={'tracks':len(part),'available':int(part.semantic_available.sum()),'low_risk':int(part.low_risk_text.sum()),
            'shared_with_training':int(part.text_seen_in_training.sum()) if split=='validation' else None,
            'flags':{flag:int(part[flag].sum()) for flag in flags}}
    public=ROOT/'reports/semantic_lyrics_audit';public.mkdir(exist_ok=True)
    (public/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
