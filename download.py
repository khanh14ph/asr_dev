from datasets import load_dataset
from tqdm import tqdm
import re
from scipy.io import wavfile
import soundfile as sf  
import librosa
from ezspeech.utils.common import load_jsonl,save_jsonl
a=load_dataset("doof-ferb/VietMed_labeled",token="")
folder="VietMed_labeled/"
lst=[]
root="/scratch/midway3/khanhnd/data/audio/"
count=0
TARGET_SR=16000
for i in tqdm(a["train"]):
    print(i)
    audio_array=i["audio"]["array"]
    # path=folder+i["audio"]["path"].replace(".mp3",".wav")
    # path=folder+str(count)+".wav"
    path=folder+i["audio"]["path"].replace(".ogg",".flac")
    text=i["transcription"].lower()

    sample_rate=i["audio"]["sampling_rate"]

    original_sr = i["audio"]["sampling_rate"]
    
    # 2. Manual Resample (only if necessary to save compute)
    if original_sr != TARGET_SR:
        # res_type='soxr_hq' is faster and high quality if you have soxr installed
        audio_resampled = librosa.resample(audio_array, orig_sr=original_sr, target_sr=TARGET_SR,res_type='soxr_hq')
    else:
        audio_resampled = audio_array
    duration = len(audio_resampled)/TARGET_SR
    sf.write(root + path,audio_resampled, TARGET_SR, format='FLAC')
    lst.append({"audio_filepath": path, "text": text, "duration": duration})
    count += 1


save_jsonl(lst, "/scratch/midway3/khanhnd/data/metadata/VietMed_labeled.jsonl")


# import glob
# from ezspeech.utils.common import save_jsonl
# import librosa
# from tqdm import tqdm
# import shutil
# txt_lst=glob.glob("/scratch/midway2/khanhnd/LibriSpeech/*/*/*/*txt")
# final=[]
# for i in tqdm(txt_lst):
#     lst=open(i).read().splitlines()
#     root_path="/".join(i.split("/")[:6])
#     for j in lst:
#         name, text= j.split(" ",1)
#         first,second=name.split("-")[:2]
#         path=root_path+"/"+first+"/"+second+"/"+ name +".flac"
#         shutil.copy(path, "/scratch/midway3/khanhnd/data/audio/LibriSpeech")
#         text=text.lower()
#         final.append({"audio_filepath": f"/scratch/midway3/khanhnd/data/audio/LibriSpeech/{name}.flac","text":text,"duration":librosa.get_duration(path=path)})
# save_jsonl(final,"/scratch/midway3/khanhnd/data/metadata/LibriSpeech.jsonl")        
