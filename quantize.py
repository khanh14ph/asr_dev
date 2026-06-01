import torch
import onnx
from onnxruntime.quantization import MatMulNBitsQuantizer
import os

def export_nemotron_components(nemotron_model, dummy_audio_input, dummy_text_input):
    """
    Exports the Encoder, Decoder, and Joiner as three separate ONNX sessions.
    (You will need to adapt the forward passes to match the exact NeMo architecture).
    """
    print("Exporting components to FP32 ONNX...")
    
    # 1. Export Encoder (Cache-aware Fast Conformer)
    # The paper notes multi-head attention should be fused into a single kernel during/after export
    torch.onnx.export(
        nemotron_model.encoder,
        args=(dummy_audio_input,),
        f="nemotron_encoder_fp32.onnx",
        export_params=True,
        opset_version=17, # MatMulNBits support requires newer opsets
        do_constant_folding=True,
        input_names=['audio_chunk', 'cache_in'],
        output_names=['encoder_features', 'cache_out']
    )

    # 2. Export Decoder (LSTM Prediction Network)
    torch.onnx.export(
        nemotron_model.decoder,
        args=(dummy_text_input,),
        f="nemotron_decoder_fp32.onnx",
        export_params=True,
        opset_version=17,
        input_names=['prev_label', 'hidden_state_in'],
        output_names=['decoder_features', 'hidden_state_out']
    )

    # 3. Export Joiner
    # Requires outputs from both the encoder and decoder to project to vocabulary space
    dummy_enc_feat = torch.randn(1, 512) 
    dummy_dec_feat = torch.randn(1, 512)
    torch.onnx.export(
        nemotron_model.joiner,
        args=(dummy_enc_feat, dummy_dec_feat),
        f="nemotron_joiner_fp32.onnx",
        export_params=True,
        opset_version=17,
        input_names=['encoder_features', 'decoder_features'],
        output_names=['logits']
    )

# ---------------------------------------------------------
# Step 2: Apply 4-bit Block Quantization (Encoder Only)
# ---------------------------------------------------------
def quantize_encoder_int4(input_onnx_path="nemotron_encoder_fp32.onnx", 
                          output_onnx_path="nemotron_encoder_int4.onnx"):
    """
    Applies weight-only block quantization to the Encoder.
    This mimics the RTN (Round-To-Nearest) / K-quant approach described in the paper.
    """
    print(f"Quantizing {input_onnx_path} to 4-bit...")
    
    # The paper specifics: 4-bit integers, block size of 32
    # This maps weights to the ONNX MatMulNBits operator
    quantizer = MatMulNBitsQuantizer(
        model=input_onnx_path,
        block_size=32,          # b=32 as per the paper
        is_symmetric=False,     # Uses scale and zero-point
        accuracy_level=0        # 0 = standard RTN. (Custom K-quant requires writing a custom ONNX pass)
    )
    
    quantizer.process()
    
    # Save the compressed encoder
    quantizer.model.save_model_to_file(output_onnx_path)
    print(f"Quantization complete. Saved to {output_onnx_path}")

# ---------------------------------------------------------
# Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    # Note: Replace `load_nemotron_checkpoint()` with your actual NeMo loading logic
    nemotron_model = load_nemotron_checkpoint("/scratch/midway3/khanhnd/asr_dev/nemotron-speech-streaming-en-0.6b.nemo")
    
    Example dummy inputs based on the chosen (7, 10, 7) streaming configuration
    dummy_audio = torch.randn(1, 80, 7) # 7 chunks of 80ms
    dummy_text = torch.zeros(1, 1, dtype=torch.long)
    
    export_nemotron_components(nemotron_model, dummy_audio, dummy_text)
    
    Only quantize the encoder! (Leaves decoder and joiner in FP32)
    # quantize_encoder_int4()
    pass