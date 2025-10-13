# test_vllm.py
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    # 1. List of prompts to test batch inference
    prompts = [
        "The capital of France is",
        "The future of AI is going to be",
        "Hello, my name is",
    ]

    # 2. Initialize the vLLM engine with a small model
    # Using gpt2 because it's small (~500MB) and downloads quickly.
    try:
        print("Loading the LLM model...")
        llm = LLM(model="gpt2")
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit()


    # 3. Set the sampling parameters for generation
    sampling_params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=30)

    # 4. Generate text for the prompts
    print("\nGenerating text...")
    outputs = llm.generate(prompts, sampling_params)
    print("✅ Generation complete!")


    # 5. Print the results
    print("\n--- Inference Results ---")
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"\nPrompt: '{prompt}'")
        print(f"Generated: '{generated_text.strip()}'")

    print("\n\n--- Your vLLM installation is working correctly! ---")