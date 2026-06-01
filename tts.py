from omnivoice import OmniVoice
import soundfile as sf
import librosa
import torch
import random
from ezspeech.utils.common import load_jsonl,save_jsonl
a=[]
valid_char=set(open("/scratch/midway3/khanhnd/Ezspeech/ezspeech/resource/vn_char.txt").read().split())
def normalize(x):
    x=x.lower()
    y=""
    for i in x:
        if i in valid_char or i==" ":
            y+=i
        else:
            y+=" "
    y=" ".join(y.split())
    return y

# a=load_jsonl("/scratch/midway3/khanhnd/data/metadata/Vietnamese.jsonl")
# model = OmniVoice.from_pretrained(
#     "k2-fsa/OmniVoice",
#     device_map="cuda:0",
#     dtype=torch.float16
# )
# audio = model.generate(
#             text="cái font chữ này mình cần đổi thành arial hay times new roman check out cái này đi",
#             ref_audio=a[0]["audio_filepath"],
#             ref_text=a[0]["text"],
#     ) # audio is a list of `np.ndarray` with shape (T,) at 24 kHz.

# audio_data = audio[0]
# audio_16k = librosa.resample(audio_data, orig_sr=24000, target_sr=16000)
# sf.write("output_16k.wav", audio_16k, 16000)



lst=[]
count=0
target_lst=open("/scratch/midway3/khanhnd/asr_dev/vietlish_dataset.txt").read().splitlines()
for i in target_lst:
    
    # while True:
    #     ref=random.choice(a)
    #     text=normalize(i)
    #     try:
    #         audio = model.generate(
    #                 text=text,
    #                 ref_audio=ref["audio_filepath"],
    #                 ref_text=ref["text"],
    #         ) # audio is a list of `np.ndarray` with shape (T,) at 24 kHz.
    #         break
    #     except:
    #         print("Empty audio:",ref["audio_filepath"] )
    #         pass

    # If you don't want to input `ref_text` manually, you can directly omit the `ref_text`.
    # The model will use Whisper ASR to auto-transcribe it.

    # audio_data = audio[0]

    # # 2. Resample from 24000 to 16000
    # audio_16k = librosa.resample(audio_data, orig_sr=24000, target_sr=16000)

    # 3. Write the file
    path="/scratch/midway2/khanhnd/data/audio/synthetic/"+str(count)+".wav"
    count+=1
    # sf.write(path, audio_16k, 16000)
    # print(path)
    lst.append({"audio_filepath":path, "text":i, "duration": librosa.get_duration(path=path)})

save_jsonl(lst,"/scratch/midway3/khanhnd/data/metadata/synthetic.jsonl")