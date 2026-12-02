"""Nested-component learning curves with fraction-specific training transforms."""
import hashlib
import io
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
import train_mert_heads_worker as cache
from mert_models import MertRegressor
OUT=Path('/opt/ml/model');DATA=Path('/opt/ml/input/data/data');CODE=Path('/opt/ml/input/data/code')
FRACTIONS=Path('/opt/ml/input/data/fractions')


def main():
    import boto3
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    config=json.loads((CODE/'training_config.json').read_text())
    raw_bytes=(DATA/'training_data.npz').read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest()!=config['training_data_sha256']:raise ValueError('Input changed')
    data=dict(np.load(io.BytesIO(raw_bytes),allow_pickle=False));del raw_bytes
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    raw,available,full_train,val=cache.validate_and_assemble(data,config)
    audio=torch.from_numpy(raw).cuda();mask=torch.from_numpy(available).cuda();vi=torch.as_tensor(val,device='cuda')
    s3=boto3.client('s3',region_name='us-west-2')
    def upload(name):s3.upload_file(str(OUT/name),config['bucket'],config['output_prefix']+'/'+name,ExtraArgs={'ServerSideEncryption':'AES256'})
    metrics=[];histories=[];runs=[];predictions={};membership={};previous=set()
    upload('cache_validation.json')
    for fraction in config['fractions']:
        tag=fraction['tag'];blob=(FRACTIONS/(tag+'.npz')).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=fraction['npz_sha256']:raise ValueError('Fraction input changed')
        part=dict(np.load(io.BytesIO(blob),allow_pickle=False));del blob
        train=np.flatnonzero(part['train_mask'])
        if not previous.issubset(train.tolist()) or not set(train).issubset(full_train.tolist()):raise ValueError('Invalid nested membership')
        previous=set(train.tolist());membership['train_mask_'+tag]=part['train_mask']
        if hashlib.sha256('\n'.join(data['track_ids'][train]).encode()).hexdigest()!=fraction['membership_sha256']:
            raise ValueError('Training IDs differ')
        sx=np.zeros((13,768),dtype=np.float64);sx2=sx.copy();count=0
        observed=train[available[train]]
        for off in range(0,len(observed),128):
            block=raw[observed[off:off+128]].astype(np.float64)
            sx+=block.sum(axis=(0,1));sx2+=(block*block).sum(axis=(0,1));count+=len(block)*6
        mean=(sx/count).astype(np.float32);scale=np.sqrt(np.maximum(sx2/count-(sx/count)**2,1e-10)).astype(np.float32)
        np.savez_compressed(OUT/('normalizer_'+tag+'.npz'),mean=mean,scale=scale);upload('normalizer_'+tag+'.npz')
        mean=torch.from_numpy(mean).cuda();scale=torch.from_numpy(scale).cuda()
        context={k:torch.from_numpy(part[k]).cuda() for k in ('x_metadata','x_summaries')}
        ti=torch.as_tensor(train,device='cuda');y=data['y'];tm=float(y[train].astype(float).mean());ts=float(y[train].astype(float).std())
        target=torch.from_numpy(((y-tm)/ts).astype(np.float32)).cuda()
        def normalized(ix):return ((audio[ix].float()-mean)/scale).clamp(-10,10)
        for seed in config['seeds']:
            for family in ['metadata','combined_mert']:
                if time.perf_counter()-start>config['worker_seconds']-180:raise RuntimeError('Budget stop before all learning-curve fits')
                run_id=tag+'_'+family+'_seed_'+str(seed);torch.manual_seed(seed)
                if family=='metadata':
                    x=context['x_metadata'];model=nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1)).cuda()
                else:model=MertRegressor(metadata_dim=context['x_summaries'].shape[1]).cuda()
                def forward(ix):
                    return model(x[ix]).flatten() if family=='metadata' else model(normalized(ix),mask[ix,None].expand(-1,6),context['x_summaries'][ix])
                def predict(ix):
                    model.eval()
                    with torch.inference_mode():pred=torch.cat([forward(b) for b in ix.split(1024)]).cpu().numpy()
                    return np.clip(pred*ts+tm,0,100)
                optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001);generator=torch.Generator().manual_seed(seed)
                best=np.inf;ref=np.inf;stale=0;best_epoch=0;state=None
                for epoch in range(1,61):
                    model.train();total=0.
                    order=ti[torch.randperm(len(train),generator=generator).to('cuda')]
                    for ix in order.split(512):
                        optimizer.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(forward(ix),target[ix]);loss.backward();optimizer.step();total+=loss.item()*len(ix)
                    pv=predict(vi);mae=float(np.abs(pv-y[val]).mean());pt=predict(ti)
                    histories.append(dict(run_id=run_id,epoch=epoch,train_mae_eval=float(np.abs(pt-y[train]).mean()),validation_mae=mae,training_mse_standardized=total/len(train)))
                    if mae<best:best=mae;best_epoch=epoch;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    if mae<ref-.005:ref=mae;stale=0
                    else:stale+=1
                    if stale>=8:break
                model.load_state_dict(state);pv=predict(vi);pt=predict(ti)
                predictions[run_id]=pv
                for split,ix,pred in [('train',train,pt),('validation',val,pv)]:
                    metrics.append(dict(run_id=run_id,fraction=fraction['fraction'],family=family,seed=seed,split=split,n_tracks=len(ix),**cache.score(y[ix],pred,data['artist_ids'][ix])))
                checkpoint=dict(state_dict=state,family=family,fraction=tag,context_dim=context['x_summaries'].shape[1],metadata_dim=context['x_metadata'].shape[1],seed=seed,best_epoch=best_epoch,epochs_run=epoch,target_mean=tm,target_scale=ts,training_config=config)
                name=run_id+'.pt';torch.save(checkpoint,OUT/name)
                model.load_state_dict(torch.load(OUT/name,map_location='cpu',weights_only=True)['state_dict']);np.testing.assert_allclose(predict(vi),pv,rtol=0,atol=1e-5)
                runs.append(dict(run_id=run_id,best_epoch=best_epoch,epochs_run=epoch,trainable_parameters=sum(p.numel() for p in model.parameters())))
                np.savez_compressed(OUT/'validation_predictions.npz',track_ids=data['track_ids'][val],artist_ids=data['artist_ids'][val],y=y[val],**predictions)
                np.savez_compressed(OUT/'training_membership.npz',track_ids=data['track_ids'],**membership)
                for filename,value in [('metrics.json',metrics),('learning_curves.json',histories),('completed_runs.json',runs)]: (OUT/filename).write_text(json.dumps(value,indent=2))
                for filename in [name,'metrics.json','learning_curves.json','completed_runs.json','validation_predictions.npz','training_membership.npz']:upload(filename)
                print(json.dumps({'completed':run_id,'validation_mae':best,'elapsed':time.perf_counter()-start}),flush=True)
                del model,optimizer;torch.cuda.empty_cache()
        del context,part;torch.cuda.empty_cache()
    (OUT/'run_summary.json').write_text(json.dumps(dict(status='completed',completed_runs=len(runs),elapsed_seconds=time.perf_counter()-start,test_scored=False,preprocessing_refitted_per_fraction=True),indent=2));upload('run_summary.json')


if __name__=='__main__':main()
