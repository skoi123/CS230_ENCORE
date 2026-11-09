"""Development-only semantic, fusion and matched within-artist objective study."""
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
from train_mert_heads_worker import validate_and_assemble,score
from semantic_artifacts import validate_embeddings
from mert_models import MertRegressor
from multimodal_models import MultimodalRegressor
from residual_fusion_models import ResidualFusionRegressor,follower_buckets,residual_fusion_loss
from artist_pairs import ArtistPairSampler,all_artist_pairs,pair_metrics,paired_loss
OUT=Path('/opt/ml/model'); CODE=Path('/opt/ml/input/data/code')
DATA=Path('/opt/ml/input/data/data'); TEXT=Path('/opt/ml/input/data/lyrics')


def residual_spec(family):
    """residual_<metadata|summaries>[_audio]_<full|noadv|nogate>: proposal model and its ablations."""
    parts=family.split('_')
    if len(parts) not in (3,4) or parts[0]!='residual' or parts[1] not in ('metadata','summaries') or parts[-1] not in ('full','noadv','nogate') or (len(parts)==4 and parts[2]!='audio'):
        raise ValueError('Unknown residual family: '+family)
    return dict(summaries=parts[1]=='summaries',use_lyrics=len(parts)==3,gated=parts[-1]!='nogate',adversarial=parts[-1]!='noadv')


def make_model(family,metadata_dim,summaries_dim):
    if family.startswith('residual_'):
        spec=residual_spec(family)
        return ResidualFusionRegressor(summaries_dim if spec['summaries'] else metadata_dim,
            use_lyrics=spec['use_lyrics'],gated=spec['gated'],adversarial=spec['adversarial'])
    if family=='metadata_reference':
        return nn.Sequential(nn.Linear(metadata_dim,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
    if family.endswith('_mert_reference'):
        return MertRegressor(metadata_dim=summaries_dim if family.startswith('summaries') else metadata_dim)
    context_dim=0 if family.startswith('pair_') else summaries_dim if family.startswith('summaries') else metadata_dim
    return MultimodalRegressor(context_dim,use_audio=family not in ['metadata_flags','metadata_lyrics'],
        use_lyrics=('multimodal' in family or family=='metadata_lyrics' or family.startswith('pair_')),
        gated=family.endswith('_gated'),broad_lyrics=family.endswith('_broad'))


def main():
    import boto3
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((CODE/'training_config.json').read_text())
    data_raw=(DATA/'training_data.npz').read_bytes()
    if hashlib.sha256(data_raw).hexdigest()!=config['training_data_sha256']: raise ValueError('Training data changed')
    data=dict(np.load(io.BytesIO(data_raw),allow_pickle=False)); del data_raw
    ids=dict(np.load(CODE/'development_ids.npz',allow_pickle=False))
    if hashlib.sha256((CODE/'development_ids.npz').read_bytes()).hexdigest()!=config['semantic_config']['input_sha256']['development_ids.npz']:
        raise ValueError('Semantic IDs changed')
    summary_raw=(TEXT/'extraction_summary.json').read_bytes()
    if hashlib.sha256(summary_raw).hexdigest()!=config['semantic_summary_sha256']: raise ValueError('Semantic summary changed')
    semantic=validate_embeddings((TEXT/'embeddings.npz').read_bytes(),json.loads(summary_raw),ids,config['semantic_config'])
    for key in ['track_ids','artist_ids','split']: np.testing.assert_array_equal(data[key],semantic[key])
    albums_raw=(CODE/'album_ids.npz').read_bytes()
    if hashlib.sha256(albums_raw).hexdigest()!=config['album_ids_sha256']: raise ValueError('Album IDs changed')
    albums=dict(np.load(io.BytesIO(albums_raw),allow_pickle=False))
    np.testing.assert_array_equal(albums['track_ids'],data['track_ids'])
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    raw,available,train,val=validate_and_assemble(data,config)
    observed=train[available[train]];total=np.zeros((13,768),dtype=np.float64);squares=total.copy();count=0
    for start in range(0,len(observed),128):
        block=raw[observed[start:start+128]].astype(np.float64)
        total+=block.sum(axis=(0,1));squares+=(block*block).sum(axis=(0,1));count+=len(block)*6
    mean=(total/count).astype(np.float32);scale=np.sqrt(np.maximum(squares/count-(total/count)**2,1e-10)).astype(np.float32)
    lyrics=semantic['vectors'].astype(np.float32); observed_text=train[semantic['low_risk'][train]]
    if not len(observed_text): raise ValueError('No low-risk training lyrics')
    lyric_mean=lyrics[observed_text].astype(np.float64).mean(axis=0).astype(np.float32)
    lyric_scale=lyrics[observed_text].astype(np.float64).std(axis=0).clip(1e-5).astype(np.float32)
    lyrics=np.clip((lyrics-lyric_mean)/lyric_scale,-10,10);lyrics[~semantic['available']]=0
    np.savez_compressed(OUT/'normalizers.npz',audio_mean=mean,audio_scale=scale,lyric_mean=lyric_mean,lyric_scale=lyric_scale)
    mean_t=torch.from_numpy(mean).cuda();scale_t=torch.from_numpy(scale).cuda()
    audio=torch.from_numpy(raw).cuda(); audio_mask=torch.from_numpy(available).cuda()
    lyrics_t=torch.from_numpy(lyrics).cuda(); low=torch.from_numpy(semantic['low_risk']).cuda();broad=torch.from_numpy(semantic['available']).cuda()
    contexts={k:torch.from_numpy(data[k]).cuda() for k in ['x_metadata','x_summaries']}
    empty=torch.empty((len(raw),0),device='cuda')
    target_mean=float(data['y'][train].astype(float).mean());target_scale=float(data['y'][train].astype(float).std())
    target=torch.from_numpy(((data['y']-target_mean)/target_scale).astype(np.float32)).cuda()
    train_ix=torch.as_tensor(train,device='cuda'); val_ix=torch.as_tensor(val,device='cuda')
    bucket_np,bucket_edges=follower_buckets(data['x_metadata'][:,0],data['split']=='train')
    buckets_t=torch.from_numpy(bucket_np).cuda()
    adversarial_weight=float(config.get('adversarial_weight',.1));huber_delta=float(config.get('huber_delta',1.))
    diagnostics=[];gates={}
    sampler=ArtistPairSampler(data['artist_ids'],data['split']=='train')
    validation_pairs=all_artist_pairs(data['artist_ids'][val]);a,b=validation_pairs
    pairs_same_album=albums['album_ids'][val][a]==albums['album_ids'][val][b]
    pairs_same_album&=albums['album_ids'][val][a]!=''
    both_observed=available[val]&semantic['low_risk'][val]
    no_shared=~semantic['shared_with_training'][val]
    sensitivities={'all':np.ones(len(a),bool),'same_album':pairs_same_album,
        'both_modalities':both_observed[a]&both_observed[b],
        'no_train_shared_text':no_shared[a]&no_shared[b]}
    predictions={};unclipped={};metrics=[];pair_results=[];histories=[];completed=[]
    s3=boto3.client('s3',region_name='us-west-2')
    def upload(name): s3.upload_file(str(OUT/name),config['bucket'],config['output_prefix']+'/'+name,ExtraArgs={'ServerSideEncryption':'AES256'})
    upload('normalizers.npz');upload('cache_validation.json')
    for family in config['families']:
      for seed in config['seeds']:
        if time.perf_counter()-started>config['worker_seconds']-240: break
        run_id=family+'_seed_'+str(seed); paired=family.startswith('pair_'); objective=family.removeprefix('pair_') if paired else None
        residual=family.startswith('residual_')
        # All three paired objectives start from exactly the same weights per seed.
        torch.manual_seed(seed)
        model=make_model(family,contexts['x_metadata'].shape[1],contexts['x_summaries'].shape[1]).cuda()
        summaries_context=family.startswith('summaries') or (residual and residual_spec(family)['summaries'])
        context=empty if paired else contexts['x_summaries' if summaries_context else 'x_metadata']
        def forward(ix,parts=False):
            if family=='metadata_reference':return model(context[ix]).flatten()
            normalized=((audio[ix].float()-mean_t)/scale_t).clamp(-10,10)
            windows=audio_mask[ix,None].expand(-1,6)
            if family.endswith('_mert_reference'):return model(normalized,windows,context[ix])
            if parts:return model(normalized,windows,context[ix],lyrics_t[ix],low[ix],broad[ix],return_parts=True)
            return model(normalized,windows,context[ix],lyrics_t[ix],low[ix],broad[ix])
        def predict(ix):
            model.eval()
            with torch.inference_mode(): p=torch.cat([forward(batch) for batch in ix.split(1024)]).cpu().numpy()
            return p*target_scale+target_mean
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001)
        generator=torch.Generator().manual_seed(seed);pair_rng=np.random.default_rng(seed)
        best=-np.inf if paired else np.inf;reference=best;stale=0;best_state=None
        for epoch in range(1,61):
            if time.perf_counter()-started>config['worker_seconds']-120: raise RuntimeError('Worker runtime bound reached')
            model.train();loss_sum=0.;examples=0;regression_sum=0.;adversarial_sum=0.
            if paired:
                # Same count/batches, pair RNG and number of forward passes for each loss.
                left,right=sampler.sample(len(train),pair_rng)
                batches=zip(np.array_split(left, int(np.ceil(len(left)/512))),np.array_split(right,int(np.ceil(len(right)/512))))
            else:
                order=train_ix[torch.randperm(len(train),generator=generator).to('cuda')]
                batches=((batch,None) for batch in order.split(512))
            for left,right in batches:
                optimizer.zero_grad(set_to_none=True)
                if paired:
                    left=torch.as_tensor(left,device='cuda');right=torch.as_tensor(right,device='cuda')
                    scores=forward(torch.cat([left,right]));l,r=scores.split(len(left))
                    loss=paired_loss(l,r,target[left],target[right],objective)
                elif residual:
                    loss,regression,adversarial=residual_fusion_loss(forward(left,parts=True),target[left],buckets_t[left],adversarial_weight,huber_delta)
                    regression_sum+=regression.item()*len(left);adversarial_sum+=adversarial.item()*len(left)
                else: loss=nn.functional.mse_loss(forward(left),target[left])
                loss.backward();optimizer.step();loss_sum+=loss.item()*len(left);examples+=len(left)
            p=predict(val_ix)
            metric=pair_metrics(data['y'][val],p,data['artist_ids'][val],validation_pairs)['artist_macro_ranking_accuracy'] if paired else float(np.abs(data['y'][val]-np.clip(p,0,100)).mean())
            improved=metric>best if paired else metric<best
            if improved:best=metric;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            significant=metric>reference+.0002 if paired else metric<reference-.005
            if significant:reference=metric;stale=0
            else:stale+=1
            history=dict(run_id=run_id,epoch=epoch,training_loss=loss_sum/examples,selection_metric=metric)
            if residual:history.update(regression_loss=regression_sum/examples,adversarial_loss=adversarial_sum/examples)
            histories.append(history)
            if epoch==1 or epoch%10==0: print(json.dumps(dict(run_id=run_id,epoch=epoch,validation_selection=metric)),flush=True)
            if stale>=8:break
        model.load_state_dict(best_state);p_val=predict(val_ix);p_train=predict(train_ix)
        both=np.empty(len(raw),np.float32);both[train]=p_train;both[val]=p_val;unclipped[run_id]=both
        # Pure pair loss has an unidentified absolute intercept: no global MAE reported.
        if family!='pair_pairwise':
            clipped=np.clip(both,0,100);predictions[run_id]=clipped
            for label,ix in [('train',train),('validation',val)]: metrics.append(dict(run_id=run_id,family=family,seed=seed,split=label,**score(data['y'][ix],clipped[ix],data['artist_ids'][ix])))
        for sensitivity,mask in sensitivities.items():
            pair_results.append(dict(run_id=run_id,family=family,seed=seed,sensitivity=sensitivity,
                **pair_metrics(data['y'][val],p_val,data['artist_ids'][val],(a[mask],b[mask]))))
        checkpoint=dict(state_dict=best_state,family=family,seed=seed,context_dim=context.shape[1],
            metadata_dim=contexts['x_metadata'].shape[1],summaries_dim=contexts['x_summaries'].shape[1],
            trainable_parameters=sum(p.numel() for p in model.parameters()),target_mean=target_mean,target_scale=target_scale,
            best_epoch=best_epoch,epochs_run=epoch,selection='artist_macro_pair_accuracy' if paired else 'validation_mae',training_config=config)
        torch.save(checkpoint,OUT/(run_id+'.pt'))
        model.load_state_dict(torch.load(OUT/(run_id+'.pt'),map_location='cpu',weights_only=True)['state_dict'])
        np.testing.assert_allclose(predict(val_ix),p_val,rtol=0,atol=1e-5)
        if residual:
            model.eval()
            with torch.inference_mode():
                outs=[forward(batch,parts=True) for batch in val_ix.split(1024)]
            gate=torch.cat([o['gate'] for o in outs]).cpu().numpy();correction=torch.cat([o['correction'] for o in outs]).cpu().numpy()*target_scale
            present=torch.cat([o['present'] for o in outs]).cpu().numpy();vb=bucket_np[val]
            entry=dict(run_id=run_id,family=family,seed=seed,validation_gate_mean=float(gate.mean()),
                validation_gate_mean_by_follower_bucket=[float(gate[vb==k].mean()) if (vb==k).any() else None for k in range(model.buckets)],
                validation_mean_abs_gated_correction_points=float(np.abs(gate*correction).mean()),
                validation_content_present_fraction=float(present.mean()))
            if model.adversarial and present.any():
                guess=torch.cat([o['adversary_logits'].argmax(dim=1) for o in outs]).cpu().numpy()
                entry.update(validation_adversary_accuracy=float((guess[present]==vb[present]).mean()),
                    validation_majority_bucket_rate=float(np.bincount(vb[present],minlength=model.buckets).max()/present.sum()))
            diagnostics.append(entry);gates[run_id+'_gate']=gate.astype(np.float32);gates[run_id+'_correction']=correction.astype(np.float32)
            np.savez_compressed(OUT/'residual_gates.npz',validation_track_ids=data['track_ids'][val],validation_follower_bucket=bucket_np[val],**gates)
            (OUT/'residual_diagnostics.json').write_text(json.dumps(diagnostics))
            for name in ['residual_gates.npz','residual_diagnostics.json']:upload(name)
        completed.append(dict(run_id=run_id,family=family,seed=seed,best_epoch=best_epoch,epochs_run=epoch,parameters=checkpoint['trainable_parameters']))
        common={k:data[k] for k in ['track_ids','artist_ids','split','y']}
        np.savez_compressed(OUT/'predictions.npz',**common,**predictions)
        np.savez_compressed(OUT/'unclipped_predictions.npz',**common,**unclipped)
        for name,value in [('metrics.json',metrics),('pair_metrics.json',pair_results),('learning_curves.json',histories),('completed_runs.json',completed)]: (OUT/name).write_text(json.dumps(value))
        for name in [run_id+'.pt','predictions.npz','unclipped_predictions.npz','metrics.json','pair_metrics.json','learning_curves.json','completed_runs.json']: upload(name)
        print(json.dumps(dict(completed=run_id,total_completed=len(completed),elapsed_seconds=time.perf_counter()-started)),flush=True)
        del model,optimizer;torch.cuda.empty_cache()
    result=dict(status='completed' if len(completed)==len(config['families'])*len(config['seeds']) else 'partial_time_limit',
        completed_runs=len(completed),elapsed_seconds=time.perf_counter()-started,test_scored=False,
        pair_training_artists=len(sampler.groups),pair_training_tracks=sum(map(len,sampler.groups)),
        pair_training_rule='Uniform artist, then two distinct songs; len(train) pairs/epoch; identical RNG and initialization across objectives.',
        pair_evaluation='All same-artist validation pairs; target ties excluded from ranking, predicted ties within1e-4 receive half credit; raw unclipped scores.',
        lyric_normalization='Fit on low-risk training text; shared basis for main and broad branches; clip +/-10, then zero missing.',
        follower_bucket_edges_standardized=bucket_edges.tolist(),adversarial_weight=adversarial_weight,huber_delta=huber_delta,
        gpu_name=torch.cuda.get_device_name(0),torch_version=str(torch.__version__))
    (OUT/'run_summary.json').write_text(json.dumps(result,indent=2));upload('run_summary.json')


if __name__=='__main__': main()
