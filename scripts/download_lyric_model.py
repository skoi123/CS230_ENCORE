"""Download the pinned public multilingual encoder; verify safetensors LFS hash."""
import hashlib
import json
from pathlib import Path
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
MODEL='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION='e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
FILES=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json',
       'sentencepiece.bpe.model','model.safetensors','1_Pooling/config.json','modules.json','sentence_bert_config.json']


def download(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    info=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+MODEL+'/revision/'+REVISION+'?blobs=true',timeout=60))
    expected={x['rfilename']:x.get('lfs',{}).get('sha256') for x in info['siblings']}
    hashes={}
    for name in FILES:
        path=folder/name;path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            part=path.with_name(path.name+'.partial')
            with urllib.request.urlopen('https://huggingface.co/'+MODEL+'/resolve/'+REVISION+'/'+name,timeout=120) as response,part.open('wb') as out:
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    out.write(block)
            part.replace(path)
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        if expected.get(name) and hashes[name]!=expected[name]:raise ValueError('Model file hash differs: '+name)
        print('Verified',name,flush=True)
    manifest=dict(model=MODEL,revision=REVISION,file_sha256=hashes,weights_lfs_sha256=expected['model.safetensors'],trust_remote_code=False)
    (folder/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':download(ROOT/'data/external/lyrics_minilm')
