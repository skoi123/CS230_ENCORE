"""Export small aggregate experiment artifacts for partner review on GitHub.

No training, network requests, raw lyric/audio copies or test predictions.
Run from any directory: python scripts/compile_results.py
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'results'
FILES = {
 'metadata_baselines_v1': ['validation_metrics.csv','mlp_seed_metrics.csv','tuning_results.csv',
     'selected_configs.json','experiment_config.json','paired_validation_bootstrap.json'],
 'content_baselines_v1': ['validation_metrics.csv','validation_subset_metrics.csv','seed_metrics.csv',
     'tuning_results.csv','selected_configs.json','experiment_config.json','paired_validation_bootstrap.json'],
 'follower_ablation_v1': ['validation_metrics.csv','seed_metrics.csv','selected_configs.json',
     'experiment_config.json','paired_validation_bootstrap.json','tuning_results.csv'],
 'development_diagnostics_v1': ['train_validation_metrics.csv','architectures.csv','within_artist_ranking.csv',
     'paired_ranking_bootstrap.json','validation_subgroups.csv','validation_calibration_bins.csv','summary.json'],
 'aws_mert_heads_v1': ['verified_metrics.csv','validation_sensitivity.csv','paired_bootstrap.json',
     'within_artist_ranking.csv','within_artist_bootstrap.json','learning_curves.json','run_summary.json',
     'cache_validation.json','verified_summary.json'],
}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    provenance={}
    files=dict(FILES)
    regularization=ROOT/'runs/aws_mert_regularization_v1'
    if (regularization/'verified_summary.json').exists():
        files['aws_mert_regularization_v1']=['verified_metrics.csv','configuration_summary.csv','experiment_config.json',
            'paired_bootstrap.json','selection.json','sensitivity.csv','within_artist_ranking.csv','within_artist_bootstrap.json',
            'learning_curves.json','completed_runs.json','reference_check.json','cache_validation.json','run_summary.json','verified_summary.json']
    learning=ROOT/'runs/artist_learning_curve_v1'
    if (learning/'verified_summary.json').exists():
        files['artist_learning_curve_v1']=['size_summary.csv','verified_validation_metrics.csv','train_validation_metrics.csv',
            'paired_size_bootstrap.json','completed_runs.json','run_summary.json','experiment_config.json',
            'verified_summary.json','learning_curves.json','cache_validation.json']
    if (ROOT/'runs/semantic_lyric_pilot_v1/summary.json').exists():
        files['semantic_lyric_pilot_v1']=['summary.json']
    for run,names in files.items():
        names=names+[p.name for p in sorted((ROOT/'runs'/run).glob('*learning_curve.csv'))]
        hashes_path=ROOT/'runs'/run/'artifact_hashes.json'
        hashes=json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
        for name in names:
            source=ROOT/'runs'/run/name
            if not source.is_file():raise FileNotFoundError(source)
            if name in hashes and sha(source)!=hashes[name]:raise ValueError('Source artifact changed: '+str(source))
            target=DEST/run/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
            provenance[str(target.relative_to(DEST))]={'source':str(source.relative_to(ROOT)),'sha256':sha(target)}
    for name in ['content_shared_lyric_sensitivity.csv','content_feasibility/summary.json',
                 'content_feasibility/lyric_repetition_summary.json']:
        source=ROOT/'reports'/name;target=DEST/'quality'/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        provenance[str(target.relative_to(DEST))]={'source':str(source.relative_to(ROOT)),'sha256':sha(target)}
    semantic_audit=ROOT/'reports/semantic_lyrics_audit/summary.json'
    if semantic_audit.exists():
        target=DEST/'quality/semantic_lyrics_audit.json';shutil.copyfile(semantic_audit,target)
        provenance[str(target.relative_to(DEST))]={'source':str(semantic_audit.relative_to(ROOT)),'sha256':sha(target)}
    prep=json.loads((ROOT/'data/processed/preparation_metadata.json').read_text())
    audit=json.loads((ROOT/'reports/preparation_audit.json').read_text())
    raw=json.loads((ROOT/'reports/data_audit.json').read_text())
    write_json(DEST/'cohort.json',{'raw_counts':raw['rows'],'raw_artist_structure':raw['artist_structure'],
        'preparation_audit':audit,'provenance':prep['provenance'],
        'split_manifest_sha256':prep['manifest_sha256'],'processed_table_sha256':prep['processed_table_sha256'],
        'note':'Preparation audit limitations describe its original stage; later MERT binary audit is in aws_mert_heads_v1/cache_validation.json.'})
    full=json.loads((ROOT/'runs/aws_mert_full_v1/coverage_audit.json').read_text())
    # Summarize reasons without copying individual preview URLs.
    full['failure_reasons']={'requires_30_second_preview':273,'invalid_30_second_waveform':4,'HTTP_404':3}
    write_json(DEST/'mert_coverage.json',full)
    job_rows=[]
    for run,field,n in [('aws_mert_sagemaker_v1','estimated_benchmark_compute_usd',12),
                        ('aws_mert_stream_pilot_v1','estimated_compute_usd',1000)]:
        summary=json.loads((ROOT/'runs'/run/'verified_summary.json').read_text())
        job_rows.append({'run':run,'attempted_tracks':n,'billable_seconds':summary['billable_seconds'],
                         'estimated_compute_usd':summary[field]})
    job_rows.append({'run':'aws_mert_full_v1','attempted_tracks':64942,'billable_seconds':14921,
                     'estimated_compute_usd':14921/3600*.736})
    job_rows.append({'run':'aws_mert_heads_v1','development_tracks':64942,'billable_seconds':570,
                     'estimated_compute_usd':570/3600*.736})
    if (regularization/'verified_summary.json').exists():
        regularized=json.loads((regularization/'verified_summary.json').read_text())
        job_rows.append({'run':'aws_mert_regularization_v1','development_tracks':64942,
            'fits':regularized['completed_runs'],'billable_seconds':regularized['billable_seconds'],
            'estimated_compute_usd':regularized['estimated_compute_usd']})
    if (learning/'verified_summary.json').exists():
        learned=json.loads((learning/'verified_summary.json').read_text())
        job_rows.append({'run':'artist_learning_curve_v1','development_tracks':64942,'fits':18,
            'billable_seconds':learned['billable_seconds'],'estimated_compute_usd':learned['estimated_compute_usd']})
    write_json(DEST/'aws_compute_log.json',{'region':'us-west-2','instance_type':'ml.g4dn.xlarge',
        'rate_usd_per_hour_used':.736,'jobs':job_rows,
        'total_billable_seconds':sum(j['billable_seconds'] for j in job_rows),
        'total_compute_estimate_usd':sum(j['estimated_compute_usd'] for j in job_rows),
        'scope':'Measured completed-job compute estimate before credits; excludes S3, logs and requests. Not an AWS billing statement.'})
    # Preserve exact per-run model names; availability means different flags across experiments.
    rows=[]
    for run in ['metadata_baselines_v1','content_baselines_v1','follower_ablation_v1']:
        with (DEST/run/'validation_metrics.csv').open() as f:
            for row in csv.DictReader(f):rows.append(dict(experiment=run,split='validation',**row))
    with (DEST/'aws_mert_heads_v1/verified_metrics.csv').open() as f:
        for row in csv.DictReader(f):rows.append(dict(experiment='aws_mert_heads_v1',**row))
    if (regularization/'verified_summary.json').exists():
        with (regularization/'verified_metrics.csv').open() as f:
            for row in csv.DictReader(f):rows.append(dict(experiment='aws_mert_regularization_v1',model=row['run_id'],**row))
    if (learning/'verified_summary.json').exists():
        with (learning/'verified_validation_metrics.csv').open() as f:
            for row in csv.DictReader(f):rows.append(dict(experiment='artist_learning_curve_v1',model=row['run_id'],**row))
    columns=['experiment','model','split','mae','rmse','spearman','artist_macro_mae','n_tracks','n_artists','train_mae']
    columns+=sorted(set().union(*(row.keys() for row in rows))-set(columns))
    with (DEST/'all_model_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    for path in DEST.rglob('*'):
        if path.is_file() and path.name!='artifact_index.json' and str(path.relative_to(DEST)) not in provenance:
            provenance[str(path.relative_to(DEST))]={'source':'Derived by scripts/compile_results.py','sha256':sha(path)}
    write_json(DEST/'artifact_index.json',{'as_of':'2026-11-06','test_scored':False,
        'description':'Aggregate review snapshot; checkpoints, per-track predictions and cached embeddings remain in private run archives.',
        'files':dict(sorted(provenance.items()))})
    print(f'Exported {len(provenance)} aggregate artifacts to results/; no model fitting or test evaluation.')


if __name__=='__main__':main()
