
# **README: Merging Fine-Tuned Adapter with Base Model and Inference with vLLM**

This repository contains two main components:

1. **`merge_model.py`**: A Python script to merge a fine-tuned model with a base model, saving the merged model locally.
2. **vLLM Inference with Chat Template**: Instructions for running inference using a fine-tuned model with **vLLM** and a **chat template**.

---

## **1. Merging Fine-Tuned Adapter with Base Model: `merge_model.py`**

### **Overview**
This script merges a fine-tuned model (adapter) with a base pre-trained model (e.g., LLaMA, Qwen) and saves the merged model locally for later inference. You can specify the paths for the base model, adapter, and the location to save the merged model via command-line arguments.

### **Usage**

1. **Clone this repository** (if applicable) and navigate to the directory.

2. **Install required dependencies**:
   ```bash
   pip install transformers peft torch
   ```

3. **Run the `merge_model.py` script** with the following arguments:
   - `--base_model`: Path or name of the pre-trained base model (e.g., "Qwen/Qwen2-7B-Instruct").
   - `--adapter`: Path to the fine-tuned adapter (e.g., "parthpatel01/qwen2-7b-it-bn-ft").
   - `--save_path`: Directory to save the merged model (e.g., "./merged_model").

   **Example**:
   ```bash
   hf auth login #optional
   python merge_model.py --base_model "Qwen/Qwen2-7B-Instruct" --adapter "parthpatel01/qwen2-7b-it-bn-ft" --save_path "./merged_model"
   ```

4. **Output**:
   The script will load the **base model** and **fine-tuned adapter**, merge them, and save the model to the specified `--save_path` directory. The directory will include:
   - `pytorch_model.bin`: The merged model weights.
   - `config.json`: The model configuration.
   - Tokenizer files: `tokenizer.json`, `tokenizer_config.json`, etc.

### **Script Breakdown**
- **`merge_and_save_model()`**:
   - Loads the **base model** and **fine-tuned adapter**.
   - Merges the adapter weights with the base model.
   - Saves the merged model and tokenizer to the specified directory.

### **Arguments**:
- `--base_model`: The base model path or model name (e.g., `Qwen/Qwen2-7B-Instruct`).
- `--adapter`: Path to the fine-tuned adapter (e.g., `parthpatel01/qwen2-7b-it-bn-ft`).
- `--save_path`: The directory where the merged model will be saved.

---

## **2. Running Inference with vLLM Using Chat Template and Messages**

### **Overview**
This section provides instructions on how to run inference using **vLLM** with a **chat template** for models like **Qwen2-7B-Instruct**. You'll use the model for **chat-based inference** by sending structured messages and receiving responses.

### **Requirements**
1. **Install vLLM**:
   ```bash
   uv pip install vllm --torch-backend=auto
   ```

2. **Ensure you have a fine-tuned model** that you saved using the `merge_model.py` script (or any other compatible model).

### **vLLM Setup**

1. **Serving the Model with vLLM**:
   To start the vLLM server and load the merged model locally, run the following command:
   ```bash
   vllm serve ./merged_model --host 0.0.0.0 --port 8000 --chat-template-content-format openai
   ```

   - **`--host 0.0.0.0`**: Binds the server to all IP addresses (for local usage or public access on a specific network).
   - **`--port 8000`**: Set the port for the API server.
   - **`--chat-template-content-format messages`**: Specifies that the input format is structured as a list of chat `messages`, which is the typical format for chat-based models. You can adjust this argument if needed, depending on the format required by your model.

2. **Chat Template Format**:
   The `messages` format should look like this when you query the server:
   ```json
   {
     "model": "your-model-name",
     "messages": [
       {"role": "system", "content": "You are a helpful assistant."},
       {"role": "user", "content": "Hello! How are you?"}
     ]
   }
   ```

3. **Send a Request to vLLM**:
   Use **curl** or any HTTP client to send a request to the vLLM server:
   ```bash
   curl -X POST http://localhost:8000/v1/chat/completions      -H "Content-Type: application/json"      -d '{
       "model": "your-model-name",
       "messages": [
         {"role": "system", "content": "You are a helpful assistant."},
         {"role": "user", "content": "Hello! How are you?"}
       ]
     }'
   ```

   This will send a query to the model, and you’ll receive the model’s response as JSON.

### **Example Request and Response**:
Example request (as shown above) will receive a response like:
```json
{
  "id": "response-id",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "your-model-name",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "I'm doing great! How can I assist you today?"
      },
      "finish_reason": "stop",
      "index": 0
    }
  ]
}
```

### **Important Notes**:
- **Model**: Ensure that the model name you specify (`your-model-name`) matches the model you served with vLLM.
- **Messages Format**: You can adjust the chat format based on your use case. If the model expects a different format (such as single string input or specific roles), modify the input format accordingly.

---


### **Conclusion**
- **`merge_model.py`**: Merges a fine-tuned adapter with a base model, saving the result locally.
- **vLLM Inference**: Runs chat-based inference using a fine-tuned model served via vLLM, with input structured in the `messages` format.

---
