# 用法

本仓库用于从教材页面图片构建概念图。

## 1. 准备环境

建议使用 Python 3.10 及以上版本。

安装依赖：

```bash
pip install -r requirements.txt
```

设置 API Key：

```bash
export DASHSCOPE_API_KEY=your_dashscope_key
export DOUBAO_API_KEY=your_doubao_key
```

- 使用 `qwen` 系列模型时，需要设置 `DASHSCOPE_API_KEY`
- 使用 `doubao` 系列模型时，需要设置 `DOUBAO_API_KEY`


## 2. 准备输入数据

将教材页面保存为图片，放入同一个目录中，支持：

- `.jpg`
- `.jpeg`
- `.png`

中文电子教材可从[国家中小学智慧教育平台电子教材](https://basic.smartedu.cn/elecEdu)获取。

例如：

```text
pic/math61/
pic/math91/
```

## 3. 运行完整流程

在仓库根目录运行：

```bash
python scripts/pipeline.py \
  --pic-dir pic/math7 \
  --model xxx
```

参数说明：

- `--pic-dir`：输入图片目录
- `--model`：主流程使用的模型名
- `--output-dir`：输出目录；不指定时默认写入 `output/<模型短名>/<数据集名>`
- `--cache-dir`：embedding 缓存目录；不指定时默认写入 `cache/`
- `--alignment-threshold`：概念合并时使用的相似度阈值
- `--refinement-threshold`：结果筛选阈值

缓存说明：

- 程序会缓存概念的 embedding，默认保存在 `cache/vocab_embeddings.json`
- 再次运行时，如果遇到已经计算过的概念，会直接复用缓存，减少重复请求
- 如需使用其他缓存目录，可通过 `--cache-dir` 指定

## 4. 输出结果

运行完成后，输出目录中通常会生成：

- `relation.json`：从页面概念链得到的相邻概念对
- `triple.json`：补全关系类型后的候选三元组
- `triple_alignment.json`：合并同一概念不同表述后的三元组
- `result.json`：最终概念图三元组

程序支持断点续跑；再次执行相同命令时，会跳过已完成且未变化的步骤。
