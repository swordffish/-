from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import torch

# 1. 加载模型配置（展示模型架构参数）
config = AutoConfig.from_pretrained(r"openai-community/gpt2")
print("=== 模型配置信息 ===")
print(f"模型层数: {config.n_layer}")             # 展示Transformer层数
print(f"注意力头数: {config.n_head}")            # 展示多头注意力机制
print(f"隐藏层维度: {config.n_embd}\n")          # 展示模型维度
                                                # 具体的参数是什么意思，不是重点，只是说明config中包含了模型的架构信息

# 2. 加载分词器（理解文本到Token的转换）            # 类似于字典，将文本转换为模型输入(数字)，以及将模型输出(数字)转换为文本
tokenizer = AutoTokenizer.from_pretrained(r"openai-community/gpt2")

# 3. 加载模型本体（权重）
model = AutoModelForCausalLM.from_pretrained(r"openai-community/gpt2")
print(f"模型参数量: {model.num_parameters() / 1e6:.1f}M 参数\n")

# 4. 输入与编码
prompt = "Once upon a time"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

# 5. 生成文本
output = model.generate(
    input_ids,
    attention_mask=torch.ones_like(input_ids), # 显式传入 attention mask 以消除警告
    max_length=100,
    temperature=0.7,      # 解释随机性与创造性
    top_k=50,             # 对比不同采样策略
    top_p=0.92,           # 对比不同采样策略
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id  # 显式处理终止符
)

# 6. 解码并打印结果
generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print("=== AI生成的文本 ===")
print(generated_text)