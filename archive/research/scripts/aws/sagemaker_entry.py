"""SageMaker entry point for the bounded, frozen-MERT benchmark."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    code = Path('/opt/ml/input/data/code')
    output = Path('/opt/ml/model')
    output.mkdir(parents=True, exist_ok=True)
    deps = Path('/tmp/encore-deps')
    # Keep the DLC's tested PyTorch 2.8 installation; isolate older Transformers.
    subprocess.run([
        sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
        '--target', str(deps), 'transformers==4.38.2', 'tokenizers==0.15.2',
        'huggingface-hub>=0.19.3,<1.0', 'numpy==1.26.4', 'scipy==1.13.1',
        'soundfile==0.13.1', 'requests',
    ], check=True, timeout=900)
    env = dict(os.environ, PYTHONPATH=str(deps), PYTHONUNBUFFERED='1')
    subprocess.run([
        sys.executable, str(code/'mert_gpu_worker.py'),
        '--manifest', str(code/'manifest.json'),
        '--model-dir', '/tmp/encore-model', '--audio-dir', '/tmp/encore-audio',
        '--output', str(output), '--device', 'cuda', '--max-seconds', '1800',
    ], env=env, check=True, timeout=2100)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        failure = Path('/opt/ml/output/failure')
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(type(error).__name__+': '+str(error)[:1500])
        raise
