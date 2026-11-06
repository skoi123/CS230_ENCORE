"""Validate frozen MERT shards and fit development-only popularity heads."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn
from mert_models import MertRegressor

OUT = Path('/opt/ml/model')
DATA = Path('/opt/ml/input/data/data')
CACHE = Path('/opt/ml/input/data/cache')
CODE = Path('/opt/ml/input/data/code')


def score(y, pred, artists):
    err = np.abs(y-pred)
    _, group = np.unique(artists,return_inverse=True)
    return {'mae':float(err.mean()),'rmse':float(np.sqrt(np.mean((y-pred)**2))),
            'spearman':float(spearmanr(y,pred).statistic),
            'artist_macro_mae':float((np.bincount(group,weights=err)/np.bincount(group)).mean())}


def validate_and_assemble(data, config):
    summary_raw=(CACHE/'extraction_summary.json').read_bytes()
    if hashlib.sha256(summary_raw).hexdigest()!=config['cache_summary_sha256']:
        raise ValueError('Cache summary hash mismatch')
    summary = json.loads(summary_raw)
    if (summary['status']!='completed' or summary['device']!='cuda' or
        summary['input_manifest_sha256']!=config['extraction_input_manifest_sha256'] or
        summary['split_manifest_sha256']!=config['split_manifest_sha256'] or
        summary['model_revision']!=config['model_revision']):
        raise ValueError('Cache identity mismatch')
    ids = data['track_ids'].tolist()
    lookup = {t:i for i,t in enumerate(ids)}
    if len(lookup)!=len(ids) or set(lookup)!={r['track_id'] for r in summary['records']}:
        raise ValueError('Cache and development label membership differ')
    work = OUT.parent/'checkpoints';work.mkdir(parents=True,exist_ok=True)
    values=np.lib.format.open_memmap(work/'mert.npy',mode='w+',dtype=np.float16,shape=(len(ids),6,13,768))
    available=np.zeros(len(ids),dtype=bool)
    seen=set();records=[];hashes={}
    for index,shard in enumerate(summary['shards']):
        name=shard['shard']
        if '/' in name or not name.startswith('shard-') or not name.endswith('.npz'):
            raise ValueError('Invalid shard name')
        raw=(CACHE/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=shard['sha256']:
            raise ValueError('Shard hash mismatch: '+name)
        if shard['input_manifest_sha256']!=summary['input_manifest_sha256']:
            raise ValueError('Shard belongs to another input manifest')
        good=[r['track_id'] for r in shard['records'] if r['status']=='success']
        with np.load(io.BytesIO(raw),allow_pickle=False) as d:
            m=d['layer_chunk_means']
            if d['track_ids'].tolist()!=good or m.shape!=(len(good),6,13,768) or m.dtype!=np.float16 or not np.isfinite(m).all():
                raise ValueError('Invalid shard data: '+name)
            np.testing.assert_array_equal(d['chunk_offsets_seconds'],np.arange(6)*5)
            rows=np.asarray([lookup[t] for t in good],dtype=np.int64)
            if seen.intersection(good):raise ValueError('Repeated extracted ID')
            values[rows]=m;available[rows]=True;seen.update(good)
        records.extend(shard['records'])
        for r in shard['records']:
            if r['status']=='success':hashes.setdefault(r['audio_sha256'],set()).add(str(data['split'][lookup[r['track_id']]]))
        if index%500==0:print(json.dumps({'verified_shards':index+1,'successful_tracks':len(seen)}),flush=True)
    if records!=summary['records'] or len(seen)!=summary['success']:
        raise ValueError('Shard/summary coverage mismatch')
    if any(len(v)>1 for v in hashes.values()):
        raise ValueError('Identical audio bytes cross train/validation; review cohort before fitting')
    if not np.array_equal(available,data['mert_available']):raise ValueError('Availability mask differs')
    values[~available]=0;values.flush()
    train=np.flatnonzero(data['split']=='train');val=np.flatnonzero(data['split']=='validation')
    if len(train)+len(val)!=len(ids) or set(data['artist_ids'][train])&set(data['artist_ids'][val]):
        raise ValueError('Invalid partitions or artist overlap')
    validation={'status':'all_shards_verified','shards':len(summary['shards']),
        'tracks':len(ids),'successful':int(available.sum()),'missing':int((~available).sum()),
        'cross_split_identical_audio_groups':0,'split_manifest_sha256':config['split_manifest_sha256'],
        'extraction_input_manifest_sha256':config['extraction_input_manifest_sha256']}
    (OUT/'cache_validation.json').write_text(json.dumps(validation,indent=2))
    return values,available,train,val


def main():
    import boto3
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((CODE/'training_config.json').read_text())
    data_bytes=(DATA/'training_data.npz').read_bytes()
    if hashlib.sha256(data_bytes).hexdigest()!=config['training_data_sha256']:
        raise ValueError('Training data hash mismatch')
    data=dict(np.load(io.BytesIO(data_bytes),allow_pickle=False));del data_bytes
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; refusing CPU fallback')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    raw,available,train,val=validate_and_assemble(data,config)
    # Fit per-layer/dimension normalization on observed training audio only.
    sum_x=np.zeros((13,768),dtype=np.float64);sum_x2=sum_x.copy();count=0
    observed=train[available[train]]
    for start in range(0,len(observed),128):
        block=raw[observed[start:start+128]].astype(np.float64)
        sum_x+=block.sum(axis=(0,1));sum_x2+=(block*block).sum(axis=(0,1));count+=len(block)*6
    mean=(sum_x/count).astype(np.float32)
    scale=np.sqrt(np.maximum(sum_x2/count-(sum_x/count)**2,1e-10)).astype(np.float32)
    np.savez_compressed(OUT/'mert_normalizer.npz',mean=mean,scale=scale)
    mean_t=torch.from_numpy(mean).cuda();scale_t=torch.from_numpy(scale).cuda()
    audio=torch.from_numpy(raw).cuda();mask=torch.from_numpy(available).cuda()
    context={k:torch.from_numpy(data[k]).cuda() for k in ('x_metadata','x_summaries')}
    def normalized(indices):
        return ((audio[indices].float()-mean_t)/scale_t).clamp(-10,10)
    fixed=torch.empty((len(raw),768),device='cuda')
    with torch.inference_mode():
        for start in range(0,len(raw),512):
            ix=torch.arange(start,min(start+512,len(raw)),device='cuda')
            fixed[ix]=normalized(ix).mean(dim=(1,2))*mask[ix,None]
    target_mean=float(data['y'][train].astype(float).mean())
    target_scale=float(data['y'][train].astype(float).std())
    target=torch.from_numpy(((data['y']-target_mean)/target_scale).astype(np.float32)).cuda()
    train_ix=torch.as_tensor(train,device='cuda');val_ix=torch.as_tensor(val,device='cuda')
    families=['metadata','metadata_availability','summaries','summaries_availability','mert_fixed','metadata_mert_fixed',
              'metadata_mert_learned','summaries_mert_learned']
    predictions={};metrics=[];histories=[]
    s3=boto3.client('s3',region_name='us-west-2')
    def upload(name):
        s3.upload_file(str(OUT/name),config['bucket'],config['output_prefix']+'/'+name,
                      ExtraArgs={'ServerSideEncryption':'AES256'})
    upload('cache_validation.json');upload('mert_normalizer.npz')
    for family in families:
        if time.perf_counter()-started>config['worker_seconds']-300:
            break
        torch.manual_seed(230)
        learned=family.endswith('_learned')
        ctx=context['x_summaries' if family=='summaries_mert_learned' else 'x_metadata']
        if learned:
            model=MertRegressor(metadata_dim=ctx.shape[1]).cuda()
        else:
            x={'metadata':context['x_metadata'],
               'metadata_availability':torch.cat([context['x_metadata'],mask[:,None]],dim=1),
               'summaries':context['x_summaries'],
               'summaries_availability':torch.cat([context['x_summaries'],mask[:,None]],dim=1),
               'mert_fixed':torch.cat([fixed,mask[:,None]],dim=1),
               'metadata_mert_fixed':torch.cat([fixed,mask[:,None],context['x_metadata']],dim=1)}[family]
            model=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Dropout(.2),
                nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1)).cuda()
        def forward(ix):
            return model(normalized(ix),mask[ix,None].expand(-1,6),ctx[ix]) if learned else model(x[ix]).flatten()
        def predict(ix):
            model.eval()
            with torch.inference_mode():
                p=torch.cat([forward(b) for b in ix.split(1024)]).cpu().numpy()
            return np.clip(p*target_scale+target_mean,0,100)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001)
        generator=torch.Generator().manual_seed(230)
        best=np.inf;reference=np.inf;stale=0;best_state=None;best_epoch=0
        for epoch in range(1,61):
            model.train();loss_sum=0.
            order=train_ix[torch.randperm(len(train),generator=generator).to('cuda')]
            for ix in order.split(512):
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.mse_loss(forward(ix),target[ix])
                loss.backward();optimizer.step();loss_sum+=loss.item()*len(ix)
            pred=predict(val_ix);mae=float(np.abs(pred-data['y'][val]).mean())
            histories.append({'family':family,'epoch':epoch,'training_mse_standardized':loss_sum/len(train),'validation_mae':mae})
            if mae<best:
                best=mae;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if mae<reference-.005:reference=mae;stale=0
            else:stale+=1
            if epoch==1 or epoch%5==0:print(json.dumps({'family':family,'epoch':epoch,'validation_mae':mae,'best_mae':best}),flush=True)
            if stale>=8:break
        model.load_state_dict(best_state)
        p_val=predict(val_ix);p_train=predict(train_ix)
        both=np.empty(len(raw),dtype=np.float32);both[train]=p_train;both[val]=p_val
        predictions[family]=both
        for label,ix,p in [('train',train,p_train),('validation',val,p_val)]:
            metrics.append(dict(model=family,split=label,n_tracks=len(ix),
                **score(data['y'][ix],p,data['artist_ids'][ix])))
        checkpoint={'state_dict':best_state,'family':family,'seed':230,'target_mean':target_mean,
            'target_scale':target_scale,'best_epoch':best_epoch,'epochs_run':epoch,
            'context_dim':ctx.shape[1] if learned else None,'input_dim':None if learned else x.shape[1],
            'trainable_parameters':sum(p.numel() for p in model.parameters()),
            'training_config':config,'architecture':'128-ReLU-dropout0.2-64-ReLU-dropout0.2-1; learned families add layer/window pooling'}
        # Reload saved parameters and reproduce validation predictions.
        path=OUT/(family+'.pt');torch.save(checkpoint,path)
        reloaded=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(reloaded['state_dict'])
        np.testing.assert_allclose(predict(val_ix),p_val,rtol=0,atol=1e-5)
        np.savez_compressed(OUT/'predictions.npz',track_ids=data['track_ids'],artist_ids=data['artist_ids'],
                            split=data['split'],y=data['y'],mert_available=available,**predictions)
        (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
        (OUT/'learning_curves.json').write_text(json.dumps(histories))
        for name in (path.name,'predictions.npz','metrics.json','learning_curves.json'):upload(name)
        print(json.dumps({'family_completed':family,'best_epoch':best_epoch,'best_validation_mae':best,
                          'elapsed_seconds':time.perf_counter()-started}),flush=True)
        del model,optimizer
        torch.cuda.empty_cache()
    (OUT/'run_summary.json').write_text(json.dumps({'status':'completed' if len(predictions)==len(families) else 'partial_time_limit',
        'families_completed':list(predictions),'elapsed_seconds':time.perf_counter()-started,
        'gpu':torch.cuda.get_device_name(0),'peak_cuda_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
        'torch_version':torch.__version__,'seed':230,'test_scored':False},indent=2))
    upload('run_summary.json')


if __name__=='__main__':main()
