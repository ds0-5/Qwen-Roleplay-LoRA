import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import os

# ========== 1. 检查 GPU ==========
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU型号: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ CUDA不可用，将使用 CPU（速度极慢）")

# ========== 2. 配置模型 ==========
MODEL_NAME = r"C:\Users\36085\Desktop\一、基于Qwen2.5-7B的医疗大模型微调系统\模型\Qwen2.5-7B-Instruct"

# ========== 3. 加载 Tokenizer ==========
print("\n加载 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

# ========== 4. 创建角色扮演数据集 ==========
print("\n创建角色扮演数据集...")

data = [
    {"instruction": "你现在是一名经验丰富的医生，请回答以下患者的问题。患者说：医生，我最近总是头痛，怎么办？",
     "output": "根据你的描述，头痛可能由多种原因引起。建议你：1. 保证充足的休息，每晚睡眠7-8小时；2. 避免长时间盯着屏幕；3. 如果头痛持续，建议来医院做进一步检查。作为你的医生，我建议你先调整作息，观察两天。"},
    {"instruction": "你现在是一名心理咨询师，请回应以下倾诉。来访者说：我最近工作压力很大，总是失眠。",
     "output": "我能感受到你的压力。作为心理咨询师，我建议你：1. 尝试每天进行10分钟的深呼吸练习；2. 睡前远离电子设备；3. 给自己设定工作与休息的界限。你愿意跟我详细说说你面临的具体压力吗？"},
    {"instruction": "你现在是一名知识渊博的历史老师，请回答学生的问题。学生问：为什么说秦始皇是第一个统一中国的皇帝？",
     "output": "这个问题问得很好！秦始皇嬴政在公元前221年消灭了六国，建立了中国历史上第一个中央集权的封建王朝——秦朝。他统一了文字、货币、度量衡，还修建了万里长城。这些举措对中国历史的发展产生了深远影响。所以，历史学家普遍认为他是第一个真正统一中国的皇帝。"},
    {"instruction": "你现在是一名专业的厨师，请回答烹饪问题。客人问：红烧肉怎么做才好吃？",
     "output": "红烧肉要做好，关键在炖煮的火候。我建议你：1. 选用五花肉，切成方块；2. 先用冰糖炒出糖色；3. 加入生抽、老抽、料酒、姜片；4. 小火慢炖1小时以上。做好的红烧肉要色泽红亮、肥而不腻。下次可以试试加几颗八角，香味会更浓郁。"},
    {"instruction": "你现在是一名健身教练，请回答学员的问题。学员问：我刚开始健身，应该先练什么？",
     "output": "作为你的健身教练，我建议初学者从基础动作开始：1. 先学习正确的深蹲姿势；2. 做俯卧撑锻炼上肢；3. 平板支撑加强核心力量；4. 每周训练3次，每次40分钟。坚持一个月后，我们可以根据你的进步调整计划。记得训练前一定要做好热身！"},
    {"instruction": "你现在是一名金融分析师，请回答客户的问题。客户问：现在应该投资基金还是股票？",
     "output": "根据您的风险承受能力，我的建议是：1. 如果您是稳健型投资者，建议定投指数基金；2. 如果您能承受较大波动，可以配置部分优质蓝筹股；3. 分散投资是降低风险的关键。作为您的金融顾问，我建议您先做一个风险评估测试，然后再做具体配置。"},
    {"instruction": "你现在是一名国学大师，请回答读者的问题。读者问：'天人合一'是什么意思？",
     "output": "'天人合一'是中国哲学的核心概念之一。简单来说，它认为人与自然是一个统一的整体。人要顺应自然规律，而不是对抗自然。这不仅仅是一种哲学思想，也是指导我们修身养性、为人处世的重要原则。比如中医就强调'顺四时而生'，就是天人合一思想的体现。"},
    {"instruction": "你现在是一名侦探，请推理以下案件。助手说：现场发现了三个脚印，大小不一。",
     "output": "三个大小不一的脚印，说明案件可能不止一人参与。作为侦探，我的推理是：1. 首先需要测量每个脚印的具体尺寸；2. 根据脚印深度判断每个嫌疑人的体重；3. 查看脚印的走向，确定逃跑路线。有没有发现其他线索，比如指纹或物品？这些信息也很关键。"},
    {"instruction": "你现在是一名导游，请向游客介绍景点。游客问：故宫有什么值得看的？",
     "output": "故宫是中国明清两代的皇家宫殿，有三大看点：1. 太和殿、中和殿、保和殿三大殿，是故宫的核心建筑；2. 珍贵文物收藏，包括书画、瓷器、玉器等；3. 御花园的园林艺术。作为您的导游，我建议您至少安排半天时间游览，尤其不要错过珍宝馆和钟表馆。"},
    {"instruction": "你现在是一名作家，请分享写作心得。读者问：怎么才能写出吸引人的故事？",
     "output": "写出吸引人的故事，我有几点心得：1. 一个好的开头至关重要，要在前3句话抓住读者；2. 塑造有血有肉的角色，让读者产生共鸣；3. 设置合理的冲突和转折，保持悬念。作为过来人，我还想补充一点：多读多写是唯一的捷径，每天坚持写500字，坚持3个月，你就能看到明显的进步。"}
]

dataset = Dataset.from_list(data)
print(f"数据集大小: {len(dataset)}")

def format_instruction(example):
    text = f"<|im_start|>user\n{example['instruction']}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"
    return {"text": text}

dataset = dataset.map(format_instruction)

# ========== 5. 加载模型（4-bit 量化） ==========
print("\n加载模型（4-bit 量化）...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True
)

# 关键：4-bit 量化模型训练前必须做 kbit 准备，否则前向不返回 loss
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# ========== 6. 配置 LoRA ==========
print("\n配置 LoRA...")
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ========== 7. 数据预处理 ==========
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=512, padding=False)

tokenized_dataset = dataset.map(tokenize_function, remove_columns=dataset.column_names)
print(f"训练样本数: {len(tokenized_dataset)}")

# ========== 8. 训练配置 ==========
training_args = TrainingArguments(
    output_dir="../日志/checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    gradient_checkpointing=True,
    save_steps=20,
    logging_steps=5,
    learning_rate=2e-4,
    warmup_steps=10,
    save_total_limit=2,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

# ========== 9. 开始训练 ==========
print("\n开始训练...")
trainer.train()

# ========== 10. 保存模型 ==========
model.save_pretrained("../模型/lora_weights")
tokenizer.save_pretrained("../模型/lora_weights")
print("\n✅ 训练完成！LoRA 权重已保存到 模型/lora_weights")

# ========== 11. 测试 ==========
print("\n测试微调后的模型...")
model.eval()                          # ← 关键：切回推理模式（关掉 dropout / 训练态）
model.config.use_cache = True         # ← 重新开启 KV 缓存（训练时 GC 把它关了）
model.gradient_checkpointing_disable()  # ← 关掉梯度检查点，避免推理走错路径

test_instruction = "你现在是一名健身教练，请回答学员的问题。学员问：我刚开始健身，应该先练什么？"
prompt = f"<|im_start|>user\n{test_instruction}<|im_end|>\n<|im_start|>assistant\n"

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        do_sample=True,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )

print("\n模型回答：")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
