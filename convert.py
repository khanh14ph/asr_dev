import os
import torch
import yaml
import shutil
import tarfile
import os
from omegaconf import OmegaConf

def pack_nemo_model(source_dir, output_filename):
    with tarfile.open(output_filename, "w") as tar:
        for item in os.listdir(source_dir):
            full_path = os.path.join(source_dir, item)
            tar.add(full_path, arcname=item)


ckpt_path = "/scratch/midway3/khanhnd/asr_dev/checkpoints/FastConformer-Hybrid-Transducer-CTC-BPE-Streaming/2026-05-24_16-57-54/checkpoints/FastConformer-Hybrid-Transducer-CTC-BPE-Streaming--val_wer=0.1128-epoch=0-last.ckpt"
tokenizer_folder="/scratch/midway3/khanhnd/Ezspeech/tokenizer/vi_spe/tokenizer_spe_bpe_v1024"

nemo_folder= "temp/"

os.makedirs(nemo_folder, exist_ok=True)
shutil.copytree(tokenizer_folder, nemo_folder, dirs_exist_ok=True)
nemo_path = "nemo_model.nemo"
a=torch.load(ckpt_path, map_location="cpu")
model_config=a["hyper_parameters"]["cfg"]
print(model_config)
model_config["tokenizer"]["model_path"]="nemo:"+"tokenizer.model"
model_config["tokenizer"]["vocab_path"]="nemo:"+"vocab.txt"
model_config["tokenizer"]["spe_tokenizer_vocab"]="nemo:"+"tokenizer.vocab"
torch.save(a["state_dict"], nemo_folder+"model_weights.ckpt")

OmegaConf.save(config=model_config, f=nemo_folder+"model_config.yaml")
pack_nemo_model(nemo_folder, nemo_path)


