# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import logging
import os
import random

import librosa
import numpy as np
from joblib import Parallel, delayed
from scipy.io import wavfile
from tqdm import tqdm

from ezspeech.utils.common import load_jsonl, save_jsonl

parser = argparse.ArgumentParser(description='Create synthetic code-switching audio and manifest data from monolingual data')

# Manifest Generation Arguments
parser.add_argument("--manifest_language1", default=None, type=str, help='Manifest file for language 1', required=True)
parser.add_argument("--manifest_language2", default=None, type=str, help='Manifest file for language 2', required=True)
parser.add_argument("--max_sample_duration_sec", default=30, type=int, help='Maximum duration of sample (sec)')
parser.add_argument("--min_sample_duration_sec", default=1, type=int, help='Minimum duration of sample (sec)')
parser.add_argument("--dataset_size_required_hrs", default=1, type=int, help='Duration of dataset required (hrs)')

# Audio Generation and Final Manifest Arguments
parser.add_argument("--audio_save_folder_path", default="/scratch/midway3/khanhnd/data/audio/code-switch", type=str, help='Path to directory where created synthetic set would be saved')
parser.add_argument("--final_manifest_save_path", default=None, type=str, help='Path to save the final created manifest', required=True)
parser.add_argument("--audio_normalized_amplitude", default=15000, type=int, help='Normalized amplitdue of audio samples')
parser.add_argument("--cs_data_sampling_rate", default=16000, type=int, help='Desired sampling rate for the audios in the generated dataset')
parser.add_argument("--sample_beginning_pause_msec", default=20, type=int, help='Pause to be added at the beginning of the sample (msec)')
parser.add_argument("--sample_joining_pause_msec", default=100, type=int, help='Pause to be added between different phrases of the sample (msec)')
parser.add_argument("--sample_end_pause_msec", default=20, type=int, help='Pause to be added at the end of the sample (msec)')
parser.add_argument("--workers", default=1, type=int, help='Number of worker processes')

args = parser.parse_args()


def create_cs_manifest(
    data_lang_0: list,
    data_lang_1: list,
    max_sample_duration_sec: int,
    min_sample_duration_sec: int,
    data_requirement_hrs: int,
):
    """
    Args:
        data_lang_0: Manifest entries from first langauge
        data_lang_1: Manifest entries from second langauge
        max_sample_duration_sec: Maximum permissible duration of generated CS sample in sec
        min_sample_duration_sec: Minimum permissible duration of generated CS sample in sec
        data_requirement_hrs: Required size of generated corpus

    Returns:
        Created synthetic CS manifest as list
    """
    total_duration = 0
    constructed_data = []
    sample_id = 0

    num_samples_lang0 = len(data_lang_0)
    num_samples_lang1 = len(data_lang_1)

    while total_duration < (data_requirement_hrs * 3600):
        created_sample_duration_sec = 0
        created_sample_dict = {}
        created_sample_dict['texts'] = []
        created_sample_dict['paths'] = []
        created_sample_dict['durations'] = []

        # Keep track of which languages have been added to the current sample
        languages_in_sample = set()
        print(total_duration)
        # The loop must continue if the duration is too short OR if we haven't seen both languages yet
        while (created_sample_duration_sec < min_sample_duration_sec) or (len(languages_in_sample) < 2):
            
            # Optional optimization: If we are over the min duration but missing a language, 
            # force the selection of the missing language to prevent the sample from getting too long.
            if created_sample_duration_sec >= min_sample_duration_sec and len(languages_in_sample) == 1:
                lang_selection = 1 if 0 in languages_in_sample else 0
            else:
                lang_selection = random.randint(0, 1)

            if lang_selection == 0:
                index = random.randint(0, num_samples_lang0 - 1)
                sample = data_lang_0[index]
            else:
                index = random.randint(0, num_samples_lang1 - 1)
                sample = data_lang_1[index]

            # Check if adding this sample exceeds the maximum allowed duration
            if (created_sample_duration_sec + sample['duration']) > max_sample_duration_sec:
                # If we still haven't met the 2-language requirement and can't fit this sample,
                # we break the inner loop to prevent exceeding the max duration limit.
                break
            else:
                created_sample_duration_sec += sample['duration']
                created_sample_dict['texts'].append(sample['text'])
                created_sample_dict['paths'].append(sample['audio_filepath'])
                created_sample_dict['durations'].append(sample['duration'])
                languages_in_sample.add(lang_selection) # Log that this language was successfully added

        # --- FIX: Ensure the generated sample actually contains both languages ---
        if len(languages_in_sample) < 2:
            # The inner loop broke before fulfilling the condition. 
            # Skip appending this invalid sample and try again.
            continue

        created_sample_dict['total_duration'] = created_sample_duration_sec

        # adding a uid which will be used to save the generated audio file later
        created_sample_dict['uid'] = sample_id
        sample_id += 1

        constructed_data.append(created_sample_dict)
        total_duration += created_sample_duration_sec

    return constructed_data


def split_list(input_list: list, num_splits: int):
    """
    Args:
        input_list: the input list to split
        num_splits: number of splits required

    Returns:
        iterator of split lists
    """
    k, m = divmod(len(input_list), num_splits)
    return (input_list[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(num_splits))


def combine_manifests(manifest_save_path: str, num_split: int):
    """
    Args:
        manifest_save_path: absolute path to save the combined manifest
        num_splits: number of splits of manifest

    Returns:
        num_samples_combined: the total number of samples in the generated dataset
    """
    num_samples_combined = 0
    base_directory = os.path.dirname(manifest_save_path)

    with open(manifest_save_path, 'w') as outfile:
        for i in range(num_split):
            split_manifest_path = os.path.join(base_directory, f'temp_{i}.json')
            data_split = load_jsonl(split_manifest_path)

            for elem in data_split:
                s = json.dumps(elem, ensure_ascii=False)
                outfile.write(s + '\n')
                num_samples_combined += 1

            # removing the intermediate file
            os.remove(split_manifest_path)

    return num_samples_combined


def create_cs_data(
    intermediate_cs_manifest_list: list,
    audio_save_folder: str,
    manifest_save_path: str,
    audio_amplitude_normalization: int,
    pause_beg_msec: int,
    pause_join_msec: int,
    pause_end_msec: int,
    cs_data_sampling_rate: int,
):
    """
    Args:
        intermediate_cs_manifest_list: the intermediate cs manifest obtained from create_cs_manifest
        audio_save_folder: Absolute path to save the generated audio samples
        manifest_save_path: Absolute path to save the corresponding manifest
        audio_amplitude_normalization: The amplitude to scale to after normalization
        pause_beg_msec: Pause to be added at the beginning of the sample (msec)
        pause_join_msec: Pause to be added between different phrases of the sample (msec)
        pause_end_msec: Pause to be added at the end of the sample (msec)
        cs_data_sampling_rate: Desired sampling rate of the generated samples
    """
    fs = cs_data_sampling_rate
    incorrect_sample_flag = 0

    with open(manifest_save_path, 'w') as outfile:
        for data in tqdm(intermediate_cs_manifest_list):
            combined_audio = []

            staring_pause = np.zeros(int(pause_beg_msec * fs / 1000))
            combined_audio += list(staring_pause)

            for index in range(len(data['texts'])):
                data_sample, fs_sample = librosa.load(data['paths'][index], sr=fs)

                if fs_sample != fs:
                    logging.error('Sampling rate error inside create_cs_data function')
                    exit()

                # Remove leading and trailing zeros
                data_sample = np.trim_zeros(data_sample)

                # take care of empty arrays: rare
                if data_sample.size == 0:
                    incorrect_sample_flag = 1
                    continue

                # normalizing data
                data_sample_norm = (
                    data_sample
                    / np.maximum(np.abs(data_sample.max()), np.abs(data_sample.min()))
                    * audio_amplitude_normalization
                )

                combined_audio += list(data_sample_norm)

                # adding small pause between segments
                if index != (len(data['texts']) - 1):
                    pause = np.zeros(int(pause_join_msec * fs / 1000))
                    combined_audio += list(pause)

            if incorrect_sample_flag == 1:
                incorrect_sample_flag = 0
                continue

            ending_pause = np.zeros(int(pause_end_msec * fs / 1000))
            combined_audio += list(ending_pause)

            sample_id = data['uid']
            audio_file_path = os.path.join(audio_save_folder, str(sample_id) + ".wav")

            # saving audio
            wavfile.write(audio_file_path, fs, np.array(combined_audio).astype(np.int16))

            # Simplified metadata format
            metadata_json = {
                'audio_filepath': audio_file_path,
                'text': ' '.join(data['texts']),
                'duration': round(float(len(combined_audio) / fs), 3)
            }

            s = json.dumps(metadata_json, ensure_ascii=False)
            outfile.write(s + '\n')


def main():
    manifest0 = args.manifest_language1
    manifest1 = args.manifest_language2
    min_sample_duration = args.min_sample_duration_sec
    max_sample_duration = args.max_sample_duration_sec
    dataset_requirement = args.dataset_size_required_hrs

    audio_save_folder = args.audio_save_folder_path
    final_manifest_save_path = args.final_manifest_save_path
    audio_amplitude_normalization = args.audio_normalized_amplitude
    pause_beg_msec = args.sample_beginning_pause_msec
    pause_join_msec = args.sample_joining_pause_msec
    pause_end_msec = args.sample_end_pause_msec
    cs_data_sampling_rate = args.cs_data_sampling_rate
    num_process = args.workers

    # Sanity Checks
    if (manifest0 is None) or (not os.path.exists(manifest0)):
        logging.error('Manifest for language 1 is incorrect or does not exist')
        return

    if (manifest1 is None) or (not os.path.exists(manifest1)):
        logging.error('Manifest for language 2 is incorrect or does not exist')
        return

    if min_sample_duration >= max_sample_duration:
        logging.error('Please ensure max_sample_duration > min_sample_duration')
        return

    if (audio_save_folder is None) or (not os.path.exists(audio_save_folder)):
        logging.error('audio_save_folder_path is incorrect or does not exist')
        return

    if final_manifest_save_path is None:
        logging.error('Please provide valid final_manifest_save_path')
        return

    # 1. Read input monolingual manifests
    logging.info('Reading monolingual manifests...')
    data_language0 = load_jsonl(manifest0)
    print("Done read first manifest")
    data_language1 = load_jsonl(manifest1)
    print("Done read second manifest")
    # 2. Create the intermediate CS data in memory
    logging.info('Creating intermediate Code-Switching manifest structure...')
    intermediate_cs_manifest = create_cs_manifest(
        data_language0, data_language1, max_sample_duration, min_sample_duration, dataset_requirement
    )

    # 3. Split the data for multiprocessing
    data_split = list(split_list(intermediate_cs_manifest, num_process))

    # 4. Generate audio and temp manifests in parallel
    logging.info('Creating synthetic audio data and processing manifests in parallel...')
    base_directory = os.path.dirname(final_manifest_save_path)
    
    Parallel(n_jobs=num_process)(
        delayed(create_cs_data)(
            split_manifest,
            audio_save_folder,
            os.path.join(base_directory, 'temp_' + str(idx) + '.json'),
            audio_amplitude_normalization,
            pause_beg_msec,
            pause_join_msec,
            pause_end_msec,
            cs_data_sampling_rate,
        )
        for idx, split_manifest in enumerate(data_split)
    )

    # 5. Combine the temporary manifests into the final unified manifest
    logging.info('Combining temporary manifests...')
    num_samples_combined = combine_manifests(final_manifest_save_path, num_process)

    print("Synthetic CS audio data saved at :", audio_save_folder)
    print("Final Synthetic CS manifest saved at :", final_manifest_save_path)
    print("Total number of samples in the generated dataset :", str(num_samples_combined))

    logging.info('Done!')


if __name__ == "__main__":
    main()