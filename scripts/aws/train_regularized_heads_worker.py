"""Depth/regularization study on exactly the original development cache and inputs."""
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
import train_mert_heads_worker as cache_worker
from regularized_mert_models import RegularizedMertRegressor

OUT=Path('/opt/ml/model');DATA=Path('/opt/ml/input/data/data')
CODE=Path('/opt/ml/input/data/code');REFERENCE=Path('/opt/ml/input/data/reference')


def main():
    import boto3
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((CODE/'training_config.json').read_text())
    raw_bytes=(DATA/'training_data.npz').read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest()!=config['training_data_sha256']:raise ValueError('Input data changed')
    data=dict(np.load(io.BytesIO(raw_bytes),allow_pickle=False));del raw_bytes
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    raw,available,train,val=cache_worker.validate_and_assemble(data,config)
    # Reuse exact training-fitted normalization, verifying its recorded identity.
    for name,expected in config['reference_sha256'].items():
        if hashlib.sha256((REFERENCE/name).read_bytes()).hexdigest()!=expected:raise ValueError('Reference changed: '+name)
    norm=dict(np.load(REFERENCE/'mert_normalizer.npz',allow_pickle=False))
    mean=torch.from_numpy(norm['mean']).cuda();scale=torch.from_numpy(norm['scale']).cuda()
    audio=torch.from_numpy(raw).cuda();mask=torch.from_numpy(available).cuda()
    context=torch.from_numpy(data['x_summaries']).cuda()
    y=data['y'];target_mean=float(y[train].astype(float).mean());target_scale=float(y[train].astype(float).std())
    target=torch.from_numpy(((y-target_mean)/target_scale).astype(np.float32)).cuda()
    train_ix=torch.as_tensor(train,device='cuda');val_ix=torch.as_tensor(val,device='cuda')
    def normalized(ix):return ((audio[ix].float()-mean)/scale).clamp(-10,10)
    def predict(model,ix):
        model.eval()
        with torch.inference_mode():
            p=torch.cat([model(normalized(b),mask[b,None].expand(-1,6),context[b]) for b in ix.split(1024)]).cpu().numpy()
        return np.clip(p*target_scale+target_mean,0,100)
    reference_predictions=dict(np.load(REFERENCE/'predictions.npz',allow_pickle=False))
    for key in ('track_ids','artist_ids','split','y','mert_available'):
        np.testing.assert_array_equal(data[key],reference_predictions[key])
    reference_checkpoint=torch.load(REFERENCE/'summaries_mert_learned.pt',map_location='cpu',weights_only=True)
    reference=RegularizedMertRegressor(context.shape[1],config['experiments'][0]).cuda()
    reference.load_state_dict(reference_checkpoint['state_dict'],strict=True)
    diff=float(np.max(np.abs(predict(reference,val_ix)-reference_predictions['summaries_mert_learned'][val])))
    if diff>1e-5:raise ValueError('Original checkpoint predictions not reproduced: '+str(diff))
    (OUT/'reference_check.json').write_text(json.dumps({'original_checkpoint_max_abs_difference':diff,
        'reference_validation_mae':float(np.abs(y[val]-reference_predictions['summaries_mert_learned'][val]).mean()),
        'input_and_mask_membership_identical':True,'normalizer_reused_unchanged':True},indent=2))
    np.savez_compressed(OUT/'mert_normalizer.npz',**norm)
    del reference;torch.cuda.empty_cache()
    s3=boto3.client('s3',region_name='us-west-2')
    def upload(name):s3.upload_file(str(OUT/name),config['bucket'],config['output_prefix']+'/'+name,
                                  ExtraArgs={'ServerSideEncryption':'AES256'})
    for name in ('cache_validation.json','reference_check.json','mert_normalizer.npz'):upload(name)
    predictions={};metrics=[];histories=[];runs=[]
    for seed in config['seeds']:
        for spec in config['experiments']:
            if time.perf_counter()-start>config['worker_seconds']-180:break
            name=spec['name'];run_id=name+'_seed_'+str(seed);run_start=time.perf_counter()
            torch.manual_seed(seed)
            model=RegularizedMertRegressor(context.shape[1],spec).cuda()
            optimizer=torch.optim.AdamW(model.parameters(),lr=spec['learning_rate'],weight_decay=spec['weight_decay'])
            generator=torch.Generator().manual_seed(seed)
            best=np.inf;reference_mae=np.inf;stale=0;best_state=None;best_epoch=0
            for epoch in range(1,61):
                model.train();loss_sum=0.
                order=train_ix[torch.randperm(len(train),generator=generator).to('cuda')]
                for ix in order.split(512):
                    optimizer.zero_grad(set_to_none=True)
                    output=model(normalized(ix),mask[ix,None].expand(-1,6),context[ix])
                    loss=nn.functional.mse_loss(output,target[ix])
                    if not torch.isfinite(loss):raise ValueError('Nonfinite loss: '+run_id)
                    loss.backward();optimizer.step();loss_sum+=loss.item()*len(ix)
                pv=predict(model,val_ix);mae=float(np.abs(pv-y[val]).mean())
                pt=predict(model,train_ix)
                histories.append(dict(run_id=run_id,seed=seed,configuration=name,epoch=epoch,
                    training_mse_standardized_with_dropout=loss_sum/len(train),
                    train_mae_eval=float(np.abs(pt-y[train]).mean()),validation_mae=mae))
                if mae<best:
                    best=mae;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                if mae<reference_mae-.005:reference_mae=mae;stale=0
                else:stale+=1
                if epoch==1 or epoch%10==0:print(json.dumps({'run':run_id,'epoch':epoch,'val_mae':mae,'best':best}),flush=True)
                if stale>=8:break
            model.load_state_dict(best_state)
            pv=predict(model,val_ix);pt=predict(model,train_ix)
            full=np.empty(len(y),dtype=np.float32);full[train]=pt;full[val]=pv;predictions[run_id]=full
            for split,ix,pred in [('train',train,pt),('validation',val,pv)]:
                metrics.append(dict(run_id=run_id,configuration=name,seed=seed,split=split,n_tracks=len(ix),
                    **cache_worker.score(y[ix],pred,data['artist_ids'][ix])))
            if run_id=='shallow_base_seed_230':
                delta=float(np.max(np.abs(full-reference_predictions['summaries_mert_learned'])))
                if delta>1e-4:raise ValueError('Retrained baseline differs from original: '+str(delta))
            checkpoint=dict(state_dict=best_state,spec=spec,seed=seed,context_dim=context.shape[1],
                best_epoch=best_epoch,epochs_run=epoch,target_mean=target_mean,target_scale=target_scale,
                trainable_parameters=sum(p.numel() for p in model.parameters()),training_config=config)
            path=OUT/(run_id+'.pt');torch.save(checkpoint,path)
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
            np.testing.assert_allclose(predict(model,val_ix),pv,rtol=0,atol=1e-5)
            runs.append(dict(run_id=run_id,configuration=name,seed=seed,best_epoch=best_epoch,epochs_run=epoch,
                trainable_parameters=checkpoint['trainable_parameters'],elapsed_seconds=time.perf_counter()-run_start))
            np.savez_compressed(OUT/'predictions.npz',track_ids=data['track_ids'],artist_ids=data['artist_ids'],
                split=data['split'],y=y,mert_available=available,**predictions)
            for filename,value in [('metrics.json',metrics),('learning_curves.json',histories),('completed_runs.json',runs)]:
                (OUT/filename).write_text(json.dumps(value,indent=2))
            for filename in (path.name,'metrics.json','learning_curves.json','completed_runs.json','predictions.npz'):upload(filename)
            print(json.dumps({'completed':run_id,'best_validation_mae':best,'elapsed':time.perf_counter()-start}),flush=True)
            del model,optimizer;torch.cuda.empty_cache()
    expected=len(config['seeds'])*len(config['experiments'])
    (OUT/'run_summary.json').write_text(json.dumps(dict(status='completed' if len(runs)==expected else 'partial_time_limit',
        completed_runs=len(runs),expected_runs=expected,elapsed_seconds=time.perf_counter()-start,
        gpu=torch.cuda.get_device_name(0),peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        torch_version=str(torch.__version__),seeds=config['seeds'],test_scored=False,
        selection='Configuration selected by seed-230 validation MAE; seeds231/232 assess stability, not replace the primary seed.'),indent=2))
    upload('run_summary.json')


if __name__=='__main__':main()
