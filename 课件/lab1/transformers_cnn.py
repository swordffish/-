import torch
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    TrainingArguments,
    Trainer
)

def main():
    print("=========================================")
    print("📦 1. 使用 Datasets 库极简加载 MNIST 数据...")
    print("=========================================")
    # 只需要一行代码即可下载并加载数据集，无需自定义 DataSet 类
    dataset = load_dataset("ylecun/mnist")
    print(f"✅ 数据集加载完成: {dataset}\n")

    print("=========================================")
    print("✨ 2. 加载预训练的特征提取器 (Image Processor)...")
    print("=========================================")
    # 我们将使用 microsoft/resnet-18，这是一个经典的预训练 CNN 图像分类模型
    model_checkpoint = "microsoft/resnet-18"
    image_processor = AutoImageProcessor.from_pretrained(model_checkpoint)
    print(f"✅ 成功加载预训练处理流程：{model_checkpoint}\n")

    # ==========================================
    # 数据预处理流水线
    # ==========================================
    # 相比 PyTorch 繁琐的 transform 定义，Transformers 提供了开箱即用的 Processor
    def preprocess_images(examples):
        # MNIST 数据是灰度图 (1通道)，但 ResNet 期望的是 RGB图 (3通道)
        # 我们可以用小技巧将其转为 RGB（有些 processor 会自动处理，这里为了稳妥手动转换）
        images = [img.convert("RGB") for img in examples['image']]
        
        # 将图片交给预设好的 processor 进行规范化、缩放和转为 tensor
        inputs = image_processor(images, return_tensors="pt")
        inputs['labels'] = examples['label']
        return inputs

    print("⏳ 正在应用预处理到数据集(批量映射)...")
    # map 操作可以直接利用多线程快速处理整个数据集
    # 为了课堂演示速度，我们只取前 2000 张由于训练，500 张用于测试
    train_dataset = dataset["train"].select(range(1000)).map(preprocess_images, batched=True, remove_columns=["image", "label"])
    test_dataset = dataset["test"].select(range(250)).map(preprocess_images, batched=True, remove_columns=["image", "label"])

    print("=========================================")
    print("🧠 3. 加载预训练模型 (无需手写网络结构)...")
    print("=========================================")
    # 同样只需一行代码，自动下载预训练权重并替换分类头为 10 分类
    # 这让学生可以站在巨人的肩膀上，直接使用最先进的模型进行微调 (Fine-tuning)
    model = AutoModelForImageClassification.from_pretrained(
        model_checkpoint,
        num_labels=10,                      # 我们有 10 个数字类别
        ignore_mismatched_sizes=True        # 忽略分类头尺寸不匹配（因为原模型是 1000 分类 ImageNet）
    )
    print(f"✅ 成功加载 ResNet-18，并替换了分类头！\n")

    # ==========================================
    # 评估指标设置
    # ==========================================
    # 使用 evaluate 库直接加载现成的准确率计算模块
    accuracy_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return accuracy_metric.compute(predictions=predictions, references=labels)

    # ==========================================
    # 4. 配置并启动 Trainer (一行代码搞定训练循环)
    # ==========================================
    print("=========================================")
    print("🔥 4. 开始极其轻松的模型微调 (Trainer API)...")
    print("=========================================")
    training_args = TrainingArguments(
        output_dir="./mnist_resnet",
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,          # 微调时学习率通常设置得比较小
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        logging_steps=10
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # 启动训练
    trainer.train()

    # ==========================================
    # 5. 模型评估与极简推理演示
    # ==========================================
    print("\n=========================================")
    print("🧪 5. 在测试集上评估...")
    print("=========================================")
    results = trainer.evaluate()
    print(f"🎯 预训练 ResNet-18 微调后的评估结果: {results}\n")

    print("=========================================")
    print("🎨 抽取样本进行推理展示...")
    print("=========================================")
    # 取几条原始测试集数据用于推理
    demo_samples = dataset["test"].select(range(10))
    real_labels = [sample["label"] for sample in demo_samples]
    
    # 自动推理不需要手写 forward 和 grad 切换，直接使用 pipeline 思想或手动过一遍 processor 即可
    # 此处为体现原生底层操作，仍拆解：
    model.eval()
    device = trainer.args.device
    demo_images = [img.convert("RGB") for img in demo_samples['image']]
    demo_inputs = image_processor(demo_images, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**demo_inputs)
        predicted_class_idx = outputs.logits.argmax(-1).cpu().tolist()

    print(f"👉 真实标签: {real_labels}")
    print(f"👉 模型预测: {predicted_class_idx}\n")
    
    sample_correct = sum(1 for p, l in zip(predicted_class_idx, real_labels) if p == l)
    print(f"✅ 在这 10 个样本中，模型预测正确了 {sample_correct} 个。")
    print("🎉 课堂展示代码运行结束！\n")

if __name__ == '__main__':
    main()
