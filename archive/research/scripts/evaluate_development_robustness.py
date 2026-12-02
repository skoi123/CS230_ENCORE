"""Re-evaluate saved models on train/validation; add within-artist robustness checks.

No fitting or test predictions. Run with the original baseline Python environment.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits

import train_metadata_baselines as trainer
from baseline_utils import bounded_predictions, metrics
from prepare_data import sha256

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/development_diagnostics_v1'
BASE = ROOT / 'runs/metadata_baselines_v1'
CONTENT = ROOT / 'runs/content_baselines_v1'


def pairwise_scores(frame, model_names, keys, scope):
    """Exclude target ties, half credit for prediction ties within 1e-4 points."""
    values = {m: {} for m in model_names}
    total_pairs, target_ties = 0, 0
    for _, indices in frame.groupby(keys, sort=True).groups.items():
        if len(indices) < 2: continue
        group = frame.loc[indices]
        left, right = np.triu_indices(len(group), 1)
        actual = group.popularity.to_numpy()
        delta = actual[left] - actual[right]
        keep = delta != 0
        total_pairs += len(delta); target_ties += int((~keep).sum())
        if not keep.any(): continue
        artist = group.artist_id.iloc[0]
        for model in model_names:
            prediction = group[model].to_numpy()
            difference = prediction[left][keep] - prediction[right][keep]
            tied = np.abs(difference) <= 1e-4
            correct = np.sign(difference) == np.sign(delta[keep])
            score = np.where(tied, 0.5, correct.astype(float))
            previous = values[model].setdefault(artist, np.zeros(3))
            previous += [score.sum(), len(score), tied.sum()]
    rows = []
    for model, artists in values.items():
        matrix = np.stack(list(artists.values()))
        rows.append({'scope': scope, 'model': model, 'pair_accuracy': matrix[:,0].sum()/matrix[:,1].sum(),
            'artist_macro_pair_accuracy': np.mean(matrix[:,0]/matrix[:,1]),
            'prediction_tie_fraction': matrix[:,2].sum()/matrix[:,1].sum(),
            'possible_pairs': total_pairs, 'target_tied_pairs_excluded': target_ties,
            'non_tied_pairs': int(matrix[:,1].sum()), 'artists_evaluated': len(artists)})
    return rows, values


def pair_bootstrap(values, reference, candidate, seed=230):
    artists = sorted(values[reference])
    a = np.stack([values[reference][x] for x in artists])
    b = np.stack([values[candidate][x] for x in artists])
    np.testing.assert_array_equal(a[:,1], b[:,1])
    differences, counts = b[:,0]-a[:,0], a[:,1]
    rng = np.random.default_rng(seed)
    samples, macros = [], []
    for _ in range(20):
        indices = rng.integers(len(artists), size=(100,len(artists)))
        samples.extend(differences[indices].sum(axis=1)/counts[indices].sum(axis=1))
        macros.extend((differences/counts)[indices].mean(axis=1))
    return {'reference': reference, 'candidate': candidate,
        'pair_accuracy_improvement': float(differences.sum()/counts.sum()),
        'pair_accuracy_improvement_95pct': np.quantile(samples,[0.025,0.975]).tolist(),
        'artist_macro_accuracy_improvement': float((differences/counts).mean()),
        'artist_macro_accuracy_improvement_95pct': np.quantile(macros,[0.025,0.975]).tolist(),
        'replicates': 2000, 'unit': 'Eligible validation artist; all eligible pairs retained together',
        'interpretation': 'Exploratory evaluation of validation-selected absolute-score models, not a separately trained pairwise model or causal identification.'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    train, val, provenance = trainer.load_development()
    for directory in [BASE, CONTENT]:
        hashes = json.loads((directory/'artifact_hashes.json').read_text())
        for name, expected in hashes.items():
            if sha256(directory/name) != expected: raise ValueError('Artifact changed: '+str(directory/name))
    prep = provenance['model_inputs']
    raw_audio = ROOT / prep['precomputed_audio_source']
    if sha256(raw_audio) != provenance['provenance']['source_sha256'][str(raw_audio.relative_to(ROOT))]:
        raise ValueError('Raw audio summaries changed')
    columns = ['track_id','album_id','split','has_audio_features','has_lyric_features'] + prep['spotify_descriptors'] + prep['precomputed_lyric_features']
    pieces = []
    for chunk in pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz', usecols=columns, chunksize=10000):
        pieces.append(chunk.loc[chunk.split.ne('test')].drop(columns='split'))
    content = pd.concat(pieces, ignore_index=True).rename(columns={c:'spotify__'+c for c in prep['spotify_descriptors']})
    audio_columns = prep['precomputed_audio_columns']
    audio = pd.read_csv(raw_audio, usecols=['track_id']+audio_columns, dtype={c:np.float32 for c in audio_columns})
    audio = audio.loc[audio.track_id.isin(content.track_id)].rename(columns={c:'audio__'+c for c in audio_columns})
    content = content.merge(audio, on='track_id', how='left', validate='one_to_one')
    content.loc[~content.has_audio_features, ['audio__'+c for c in audio_columns]] = np.nan
    content.loc[~content.has_lyric_features, prep['precomputed_lyric_features']] = np.nan
    train = train.merge(content, on='track_id', how='left', validate='one_to_one')
    val = val.merge(content, on='track_id', how='left', validate='one_to_one')
    del audio, content, pieces
    meta_encoder = joblib.load(BASE/'models/metadata_encoder.joblib')
    content_encoder = joblib.load(CONTENT/'models/content_encoder.joblib')
    m_train, m_val = meta_encoder.transform(train), meta_encoder.transform(val)
    c_train, c_val = content_encoder.transform(train), content_encoder.transform(val)
    flags = ['has_audio_features','has_lyric_features']
    f_train, f_val = train[flags].to_numpy(dtype=np.float32), val[flags].to_numpy(dtype=np.float32)
    n_audio = len(prep['spotify_descriptors'])+len(audio_columns)

    def inputs(name, m, c, f):
        if name == 'metadata_mlp': return m
        if name == 'audio_only': return np.concatenate([c[:,:n_audio],f[:,:1]],axis=1)
        if name == 'lyrics_only': return np.concatenate([c[:,n_audio:],f[:,1:]],axis=1)
        if name == 'content_only': return np.concatenate([c,f],axis=1)
        if name == 'metadata_availability': return np.concatenate([m,f],axis=1)
        if name == 'metadata_audio': return np.concatenate([m,c[:,:n_audio],f[:,:1]],axis=1)
        if name == 'metadata_content': return np.concatenate([m,c,f],axis=1)
        raise ValueError(name)

    selected_base = json.loads((BASE/'selected_configs.json').read_text())
    selected_content = json.loads((CONTENT/'selected_configs.json').read_text())
    reference = pd.read_csv(CONTENT/'validation_predictions.csv').set_index('track_id').loc[val.track_id]
    predictions = val[['track_id','artist_id','album_id','split_group_id','popularity']].copy()
    rows, architectures, checks = [], [], {}

    def record(name, train_pred, val_pred):
        train_pred, val_pred = bounded_predictions(train_pred), bounded_predictions(val_pred)
        if name in reference:
            difference = float(np.max(np.abs(val_pred-reference[name].to_numpy())))
            checks[name+'_saved_prediction_max_abs_difference'] = difference
            np.testing.assert_allclose(val_pred, reference[name], rtol=0, atol=1e-5)
        for split, frame, prediction in [('train',train,train_pred),('validation',val,val_pred)]:
            rows.append({'model':name,'split':split,**metrics(frame.popularity.to_numpy(),prediction,frame.artist_id.to_numpy()),
                'mean_actual_minus_prediction': float(np.mean(frame.popularity.to_numpy()-prediction))})
        predictions[name] = val_pred
        print(name,'train MAE',rows[-2]['mae'],'validation MAE',rows[-1]['mae'],flush=True)

    for name in ['training_median','training_mean']:
        value = selected_base[name]['constant']
        record(name,np.full(len(train),value),np.full(len(val),value))
    for name in ['metadata_ridge','metadata_tree']:
        model = joblib.load(BASE/'models'/f'{name}.joblib')
        a,b = (sparse.csr_matrix(m_train),sparse.csr_matrix(m_val)) if name.endswith('ridge') else (m_train,m_val)
        record(name,model.predict(a),model.predict(b))
    all_selected = {'metadata_mlp':(BASE,selected_base['metadata_mlp']), **{k:(CONTENT,v) for k,v in selected_content.items()}}
    for name,(directory,description) in all_selected.items():
        checkpoint = torch.load(directory/description['checkpoint'],map_location='cpu',weights_only=True)
        model = trainer.build_mlp(checkpoint['input_dim'],checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])
        a,b = inputs(name,m_train,c_train,f_train),inputs(name,m_val,c_val,f_val)
        predict = lambda x: trainer.neural_predict(model,torch.from_numpy(x),checkpoint['target_mean'],checkpoint['target_scale'])
        record(name,predict(a),predict(b))
        architectures.append({'model':name,'input_dim':checkpoint['input_dim'],
            'hidden_layers': ' → '.join(map(str,checkpoint['config']['hidden'])),
            'activation':'ReLU','dropout':checkpoint['config']['dropout'],
            'trainable_parameters':checkpoint['trainable_parameters'],'best_epoch':checkpoint['best_epoch'],
            'learning_rate':checkpoint['config']['learning_rate'],'weight_decay':checkpoint['config']['weight_decay']})
    pd.DataFrame(rows).to_csv(OUT/'train_validation_metrics.csv',index=False)
    pd.DataFrame(architectures).to_csv(OUT/'architectures.csv',index=False)
    predictions.to_csv(OUT/'validation_predictions.csv',index=False)
    selected_models = ['metadata_mlp','metadata_audio','metadata_content']
    pair_rows, pair_intervals = [], {}
    for scope,keys in [('same_artist',['artist_id']),('same_artist_album',['artist_id','album_id'])]:
        result, values = pairwise_scores(predictions,selected_models,keys,scope)
        pair_rows.extend(result)
        pair_intervals[scope] = pair_bootstrap(values,'metadata_mlp','metadata_content')
    pd.DataFrame(pair_rows).to_csv(OUT/'within_artist_ranking.csv',index=False)
    trainer.write_json(OUT/'paired_ranking_bootstrap.json',pair_intervals)
    bins = [-np.inf]+json.loads((BASE/'follower_bin_edges.json').read_text())['training_log1p_followers_quantiles']+[np.inf]
    subgroups, calibration = [], []
    scopes = {
        'follower_bin':pd.cut(val.log1p_followers,bins=bins,labels=['lowest','low','middle','high','highest']),
        'genre_availability':val.genres_json.map(lambda s:'empty' if not json.loads(s) else 'present'),
        'content_summary_availability':np.where(val.has_audio_features & val.has_lyric_features,'both_present','one_or_more_missing'),
    }
    for scope,groups in scopes.items():
        for group in pd.unique(groups):
            mask = np.asarray(groups == group)
            for name in selected_models:
                subgroups.append({'scope':scope,'group':str(group),'model':name,
                    **metrics(val.loc[mask,'popularity'].to_numpy(),predictions.loc[mask,name].to_numpy(),val.loc[mask,'artist_id'].to_numpy())})
    for name in selected_models:
        grouped = predictions[['popularity',name]].copy()
        grouped['predicted_bin'] = pd.cut(grouped[name],bins=np.arange(0,101,10),include_lowest=True)
        for key,group in grouped.groupby('predicted_bin',observed=True):
            calibration.append({'model':name,'predicted_bin':str(key),'n_tracks':len(group),
                'mean_predicted':float(group[name].mean()),'mean_actual':float(group.popularity.mean()),
                'mean_actual_minus_prediction':float((group.popularity-group[name]).mean())})
    pd.DataFrame(subgroups).to_csv(OUT/'validation_subgroups.csv',index=False)
    pd.DataFrame(calibration).to_csv(OUT/'validation_calibration_bins.csv',index=False)
    summary = {'test_evaluated':False,'fitting_performed':False,'manifest_sha256':provenance['manifest_sha256'],
        'script_sha256':sha256(Path(__file__)),'saved_prediction_checks':checks,
        'pairwise_rule':'Unordered pairs within held-out artist; exclude target ties; prediction differences <=1e-4 popularity points count as ties with half credit. Same-album sensitivity aggregates pairs by artist for macro metrics and bootstrap.',
        'limitations':['Validation has been used for selection; robustness analyses are exploratory.',
            'Networks have different parameter counts as input groups change.',
            'Within-artist checks evaluate existing absolute-score regressors; no pairwise-loss model has been trained.',
            'A moderate training-validation gap does not rule out overfitting or guarantee test generalization.']}
    trainer.write_json(OUT/'summary.json',summary)
    print(pd.DataFrame(pair_rows).to_string(index=False),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4): main()
