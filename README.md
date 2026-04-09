# Captcha Siamese

基于孪生神经网络的验证码识别项目。

## 项目结构

```
captcha-siamese/
├── README.md
├── requirements.txt
├── src/
│   ├── model.py       # 孪生网络模型
│   ├── train.py       # 训练代码
│   ├── recognize.py   # 识别代码
│   └── utils.py       # 工具函数
├── data/              # 数据目录 (gitignore)
└── templates/         # 字符模板
```

## 安装

```bash
pip install -r requirements.txt
```

## 使用

### 训练

```bash
python src/train.py --data_dir data/ --epochs 100
```

### 识别

```bash
python src/recognize.py --image path/to/captcha.png --templates templates/
```

## 模型架构

使用孪生神经网络进行 one-shot learning，适合字符模板匹配场景。

- 共享权重的双分支网络
- 对比损失函数 (Contrastive Loss)
- 支持任意字符集扩展