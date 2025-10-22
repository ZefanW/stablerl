import os
import shutil
import glob
import torch
from transformers import AutoModelForCausalLM


# Your provided function, slightly adapted for integration
def convert_pt_to_hf(pt_file_path: str, hf_template_folder: str, output_folder: str, gpu_id=0):
    """
    Converts a .pt state_dict checkpoint into a full Hugging Face model directory.
    This function is designed to be idempotent; it will do nothing if the output folder
    already exists.
    """
    if os.path.exists(output_folder):
        print(f"[{os.getpid()}] Converted model already exists at {output_folder}. Skipping conversion.")
        return

    print(f"[{os.getpid()}] Starting conversion for {pt_file_path} on GPU {gpu_id}...")

    # Create a temporary directory for conversion to prevent corruption
    temp_output_folder = output_folder + "_tmp"
    if os.path.exists(temp_output_folder):
        shutil.rmtree(temp_output_folder)

    try:
        shutil.copytree(hf_template_folder, temp_output_folder)

        # Remove any old weight files from the template
        for f in glob.glob(os.path.join(temp_output_folder, '*.safetensors')):
            os.remove(f)
        for f in glob.glob(os.path.join(temp_output_folder, '*.bin')):
            os.remove(f)

        device = f'cuda:{gpu_id}'
        model = AutoModelForCausalLM.from_pretrained(
            hf_template_folder,  # Load from the copied template
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=device
        )
        print(f"[{os.getpid()}] Template model loaded on {device}.")

        state_dict = torch.load(pt_file_path, map_location=device)
        print(f"[{os.getpid()}] .pt state_dict loaded onto {device}.")

        model.load_state_dict(state_dict, strict=False)
        print(f"[{os.getpid()}] State_dict loaded into model.")

        model.save_pretrained(temp_output_folder)
        print(f"[{os.getpid()}] Model saved to temporary directory: {temp_output_folder}")

        # Atomically move the completed model to the final destination
        os.rename(temp_output_folder, output_folder)
        print(f"[{os.getpid()}] Conversion complete. Final model at: {output_folder}")

    except Exception as e:
        print(f"[{os.getpid()}] ERROR during conversion: {e}")
        # Clean up temporary directory on failure
        if os.path.exists(temp_output_folder):
            shutil.rmtree(temp_output_folder)
        raise  # Re-raise the exception to halt the worker for this job
    finally:
        # Clean up memory
        del model
        del state_dict
        torch.cuda.empty_cache()

if __name__=="__main__":
    convert_pt_to_hf('/cephfs/shared/huggingface/minicpmv45-ckpt/sft/20k/minicpm-v_10000.pt','/cephfs/shared/huggingface/MiniCPM-V-4_5','/cephfs/shared/tmp_model/sft_20k',0)