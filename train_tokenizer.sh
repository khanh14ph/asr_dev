NEMO_DIR='/scratch/midway3/khanhnd/NeMo'
python $NEMO_DIR/scripts/tokenizers/process_asr_text_tokenizer.py \
    --manifest="/scratch/midway3/khanhnd/data/metadata/merged.jsonl" \
    --data_root="/scratch/midway3/khanhnd/Ezspeech/tokenizer/vi_spe" \
    --vocab_size=1024 \
    --tokenizer="spe" \
    --spe_type="bpe" \
    --spe_character_coverage=1 \
    --log