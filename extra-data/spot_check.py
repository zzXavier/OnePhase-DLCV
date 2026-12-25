"""Compare one staged result to the unmodified single-image entry point.

Only swap the loader to use Diffusers model-level CPU offload on 8 GB hardware.
Both invocations share the same checkpoint, flags, crop, and random seed.
"""
from pathlib import Path
import argparse,sys,json
from unittest.mock import patch
import torch
import numpy as np
from PIL import Image
from diffusers import AutoPipelineForText2Image

data=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--model",type=Path,required=True)
parser.add_argument("--dest",type=Path,default=data/'check')
opts=parser.parse_args()
opts.dest.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(data/'code'))
import run
proto=json.loads((data/'protocol.json').read_text())
test=(opts.dest/'spot.png').resolve()
args=['run.py','--input-image',str((data/'refs/astronaut.png').absolute()),
      '--model-path',str(opts.model.resolve()),'--local-files-only',
      '--output-path',str(test),'--prompt',proto['prompts']['desert'],'--seed','42',
      '--radius','0.24','--transition-width','0.06','--gamma','1.0','--phase-alpha','1.0','--midblock-alpha','1.0']
torch.set_num_threads(4)
def loader(path,device,dtype,allow_download,revision):
    assert not allow_download
    pipe=AutoPipelineForText2Image.from_pretrained(path,torch_dtype=dtype,variant="fp16",local_files_only=True,use_safetensors=True)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe

with patch.object(run,'load_pipeline',loader),patch.object(sys,'argv',args):
    run.main()
ref=np.asarray(Image.open(data/'outputs/astronaut__desert__42__full.png').convert('RGB'),dtype=int)
comp=np.asarray(Image.open(test).convert('RGB'),dtype=int)
delta=np.abs(ref-comp)
result={'case':'astronaut__desert__42__full','api':'supplied run.main() with Diffusers CPU offload loader','exact_rgb':bool(np.array_equal(ref,comp)),'maximum_abs_diff':int(delta.max()),'mean_abs_diff':float(delta.mean())}
print(result)
(opts.dest/'spot.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
