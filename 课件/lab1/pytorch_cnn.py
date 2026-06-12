import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time

def main():
    # ==========================================
    # 1. 检查计算设备 (支持 CPU / CUDA / Apple MPS)
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=========================================")
    print(f"🚀 正在使用的计算设备: {device}")
    print(f"=========================================\n")

    # ==========================================
    # 2. 定义超参数
    # ==========================================
    num_epochs = 3           # 训练轮数（课堂演示建议设置较小，比如3-5）
    batch_size = 64          # 批处理大小
    learning_rate = 0.001    # 学习率

    # ==========================================
    # 3. 数据预处理与加载
    # ==========================================
    print("📦 正在下载并加载 MNIST 数据集...")
    transform = transforms.Compose([
        transforms.ToTensor(), # 将图片转换为 Tensor，并将像素值从 [0, 255] 归一化到 [0, 1]
        transforms.Normalize((0.1307,), (0.3081,)) # 使用 MNIST 数据集的总体均值和标准差进行标准化
    ])

    # 训练集
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

    # 测试集
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

    print(f"✅ 数据集加载完成！")
    print(f"📊 训练集大小: {len(train_dataset)} 张图片")
    print(f"📊 测试集大小: {len(test_dataset)} 张图片\n")

    # ==========================================
    # 4. 定义卷积神经网络 (CNN) 模型
    # ==========================================
    class SimpleCNN(nn.Module):
        def __init__(self):
            super(SimpleCNN, self).__init__()
            # 第一层卷积：输入通道 1 (灰度图)，输出通道 16，卷积核大小 3x3，步长 1，填充 1
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
            self.relu1 = nn.ReLU()
            # 第一层池化：最大池化，核大小 2x2
            self.pool1 = nn.MaxPool2d(kernel_size=2)
            
            # 第二层卷积：输入通道 16，输出通道 32
            self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
            self.relu2 = nn.ReLU()
            # 第二层池化
            self.pool2 = nn.MaxPool2d(kernel_size=2)
            
            # 全连接层
            # 原始图片是 28x28。经过两次 2x2 的空间池化后，高宽变为 7x7。
            # 特征图数量为 32，所以展平后的特征数为 32 * 7 * 7
            self.fc1 = nn.Linear(32 * 7 * 7, 128)
            self.relu3 = nn.ReLU()
            self.fc2 = nn.Linear(128, 10) # 最终输出 10 个类别 (0-9数字)

        def forward(self, x):
            # 提取特征
            x = self.pool1(self.relu1(self.conv1(x)))
            x = self.pool2(self.relu2(self.conv2(x)))
            
            # 展平特征图，准备进入全连接层
            x = x.view(-1, 32 * 7 * 7)
            
            # 分类器
            x = self.relu3(self.fc1(x))
            x = self.fc2(x)
            return x

    model = SimpleCNN().to(device)
    print(f"🧠 模型结构如下:\n{model}\n")

    # ==========================================
    # 5. 定义损失函数和优化器
    # ==========================================
    criterion = nn.CrossEntropyLoss() # 交叉熵损失函数（非常适合多分类问题）
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # ==========================================
    # 6. 训练网络
    # ==========================================
    print("=========================================")
    print("🔥 开始训练模型...")
    print("=========================================")
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train() # 切换至训练模式
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (images, labels) in enumerate(train_loader):
            # 将数据传输到指定的计算设备 (GPU / CPU)
            images = images.to(device)
            labels = labels.to(device)
            
            # 核心三步曲：前向传播 -> 计算损失 -> 反向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad() # 清空过往的历史梯度
            loss.backward()       # 反向传播，计算当前梯度
            optimizer.step()      # 根据梯度更新网络参数
            
            # 统计数据（用于实时呈现给观众）
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1) # 获取概率最高的类别索引
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 定期打印训练进度（每隔一段批次打印一次）
            if (i + 1) % 200 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], "
                      f"Loss: {loss.item():.4f}, 训练集实时准确率: {100 * correct / total:.2f}%")

    print(f"\n✨ 训练完成! 耗时: {time.time() - start_time:.2f} 秒.\n")

    # ==========================================
    # 7. 在测试集上评估模型
    # ==========================================
    print("=========================================")
    print("🧪 开始在测试集上评估模型...")
    print("=========================================")
    model.eval() # 切换至评估模式 (关闭 Dropout 和 BatchNorm 的特殊行为)
    test_correct = 0
    test_total = 0

    # 评估时不需要在计算图上保存梯度，以节约显存加速计算
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    print(f"🎯 模型在 {test_total} 张测试图片上的最终准确率: {100 * test_correct / test_total:.2f}% \n")

    # ==========================================
    # 8. 进行样本的推理展示 (仅终端打印)
    # ==========================================
    print("=========================================")
    print("🎨 抽取样本进行推理展示...")
    print("=========================================")
    # 获取一批随机的测试图像
    dataiter = iter(test_loader)
    images, labels = next(dataiter)

    # 取出前 10 张图片进行展示
    num_samples = 10
    sample_images = images[:num_samples].to(device)
    sample_labels = labels[:num_samples].to(device)

    # 执行推理
    with torch.no_grad():
        outputs = model(sample_images)
        _, predicted = torch.max(outputs, 1)

    print(f"👉 真实标签: {sample_labels.tolist()}")
    print(f"👉 模型预测: {predicted.tolist()}\n")

    # 简单统计一下这批样本的准确率
    sample_correct = (predicted == sample_labels).sum().item()
    print(f"✅ 在这 {num_samples} 个样本中，模型预测正确了 {sample_correct} 个。")
    print("🎉 程序运行结束。")

if __name__ == '__main__':
    main()
