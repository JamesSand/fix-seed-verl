from transformers import AutoModelForCausalLM, AutoTokenizer

# model_name = "Suu/Klear-Reasoner-8B"
# model_name = 'Qwen/Qwen3-8B'
# model_name = 'Qwen/Qwen3-0.6B'

# model_name = "./models/Qwen2.5-Math-7B"

model_name = "Qwen/Qwen3-4B-Instruct-2507"
# model_name = 'Qwen/Qwen3-8B-base'

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)


model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# prepare the model input
prompt = r"Chloe and Zoe are both students in Ms. Demeanor's math class. Last night, they each solved half of the problems in their homework assignment alone and then solved the other half together. Chloe had correct answers to only $80\%$ of the problems she solved alone, but overall $88\%$ of her answers were correct. Zoe had correct answers to $90\%$ of the problems she solved alone. What was Zoe's  overall percentage of correct answers? Let's think step by step and output the final answer within \boxed{}."
messages = [
    {
        "role": "system",
        "content": r"Please reason step by step, and put your final answer within \boxed{}."
    },
    {
        "role": "user", 
        "content": prompt
    }
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
)
print(text)

model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
# conduct text completion
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=2048
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("thinking content:", thinking_content)
print("content:", content)
