#!/usr/bin/env bash
# SkillZero 环境修复脚本
set -e
source /root/miniconda/etc/profile.d/conda.sh
RUN="conda run -n skillzero --no-banner"

echo "=== 修复 PyTorch 版本 ==="
# 先卸载错误版本
$RUN pip uninstall torch torchvision torchaudio -y 2>/dev/null || true
# 安装正确版本 2.6.0 + CUDA 12.4
$RUN pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -5

echo "=== 修复 transformers 版本 ==="
# vLLM 0.10.0 需要 transformers>=4.53.2，但 SkillZero 指定 4.51.1
# 用 vLLM 兼容的版本
$RUN pip install "transformers>=4.53.2,<4.58" 2>&1 | tail -3

echo "=== 重装 vLLM ==="
$RUN pip install vllm==0.10.0 2>&1 | tail -5

echo "=== 编译 Flash Attention (5-10分钟) ==="
$RUN pip install flash-attn==2.7.4.post1 --no-build-isolation 2>&1 | tail -5

echo "=== 安装 SkillZero ==="
cd /root/SkillZero
$RUN pip install -e . 2>&1 | tail -5

echo "=== 下载 ALFWorld 数据 ==="
$RUN alfworld-download -f 2>&1 | tail -5

echo "=== 验证 ==="
$RUN python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPUs: {torch.cuda.device_count()}')
import vllm; print(f'vLLM: {vllm.__version__}')
import flash_attn; print(f'FlashAttn: {flash_attn.__version__}')
import transformers; print(f'Transformers: {transformers.__version__}')
import alfworld; print('ALFWorld: OK')
print('ALL CHECKS PASSED')
"
echo "=== FIX COMPLETE ==="
