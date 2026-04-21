FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /workspace

# 安装项目依赖，确保容器与本地训练环境一致
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 拷贝源码
COPY . /workspace

# 默认命令：打印帮助，避免容器启动即训练
CMD ["python", "-m", "src.cli.train", "--help"]
