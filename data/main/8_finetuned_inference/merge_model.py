import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def merge_and_save_model(base_model_path, adapter_path, save_path):
    # Load the base model
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path)

    # Load the fine-tuned adapter (LoRA or PEFT adapter)
    ft_model = PeftModel.from_pretrained(base_model, adapter_path, trust_remote_code=True)

    # Merge the LoRA adapter into the base model
    merged_model = ft_model.merge_and_unload()

    # Save the merged model and tokenizer locally
    merged_model.save_pretrained(save_path)

    # Save the tokenizer as well
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.save_pretrained(save_path)

    print(f"Model saved to {save_path}")

def main():
    # Set up the argument parser
    parser = argparse.ArgumentParser(description="Merge a fine-tuned adapter with a base model.")
    
    # Add arguments for base model, adapter, and save path
    parser.add_argument('--base_model', type=str, required=True, help="Path or model name for the base model (e.g., 'Qwen/Qwen2-7B-Instruct').")
    parser.add_argument('--adapter', type=str, required=True, help="Path to the fine-tuned adapter (e.g., 'parthpatel01/qwen2-7b-it-bn-ft').")
    parser.add_argument('--save_path', type=str, required=True, help="Directory to save the merged model (e.g., './merged_model').")

    # Parse the arguments
    args = parser.parse_args()

    # Call the merge and save function
    merge_and_save_model(args.base_model, args.adapter, args.save_path)

if __name__ == "__main__":
    main()
