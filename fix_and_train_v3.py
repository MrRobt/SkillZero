import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(ssh, cmd, timeout=300):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip(), stdout.channel.recv_exit_status()

# 直接执行修复步骤（不用脚本，避免conda版本差异）
print("=== 1. 修复PyTorch版本 ===")
out, err, code = run(ssh, "source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && pip uninstall torch torchvision torchaudio -y 2>/dev/null; pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -5", timeout=600)
print(f"  out: {out}")
print(f"  err: {err[:200]}")

print("\n=== 2. 修复transformers版本 ===")
out, err, code = run(ssh, "source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && pip install 'transformers>=4.53.2,<4.58' 2>&1 | tail -3", timeout=120)
print(f"  {out}")

print("\n=== 3. 重装vLLM ===")
out, err, code = run(ssh, "source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && pip install vllm==0.10.0 2>&1 | tail -5", timeout=600)
print(f"  {out}")

print("\n=== 4. 编译Flash Attention (5-10分钟) ===")
out, err, code = run(ssh, "source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && pip install flash-attn==2.7.4.post1 --no-build-isolation 2>&1 | tail -5", timeout=900)
print(f"  {out}")

print("\n=== 5. 安装SkillZero ===")
out, err, code = run(ssh, "source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && cd /root/SkillZero && pip install -e . 2>&1 | tail -5", timeout=300)
print(f"  {out}")

print("\n=== 6. 下载ALFWorld数据 ===")
out, err, code = run(ssh, "source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && alfworld-download -f 2>&1 | tail -5", timeout=120)
print(f"  {out}")

print("\n=== 7. 验证环境 ===")
out, err, code = run(ssh, """source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPUs: {torch.cuda.device_count()}')
try:
    import vllm; print(f'vLLM: {vllm.__version__}')
except: print('vLLM: MISSING')
try:
    import flash_attn; print(f'FlashAttn: {flash_attn.__version__}')
except: print('FlashAttn: MISSING')
try:
    import transformers; print(f'Transformers: {transformers.__version__}')
except: print('Transformers: MISSING')
try:
    import alfworld; print('ALFWorld: OK')
except: print('ALFWorld: MISSING')
try:
    from verl.trainer.main_ppo import main; print('veRL: OK')
except Exception as e: print(f'veRL: {e}')
" 2>&1""", timeout=60)
print(f"  {out}")

# 如果验证通过，启动训练
if "PyTorch: 2.6.0" in out and "veRL: OK" in out:
    print("\n=== 环境验证通过! 启动训练! ===")
    
    # 准备数据
    out, err, code = run(ssh, """source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && cd /root/SkillZero && python -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size 128 2>&1 | tail -5""", timeout=120)
    print(f"  数据准备: {out}")
    
    # 后台启动训练
    out, err, code = run(ssh, """cd /root/SkillZero && nohup bash -c 'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && bash scripts/self_evolution_train.sh' > /root/skillzero_train.log 2>&1 & echo $!""")
    pid = out.strip().split('\n')[-1]
    print(f"  训练PID: {pid}")
    
    time.sleep(5)
    out, _, _ = run(ssh, f"ps -p {pid} --no-headers 2>/dev/null")
    if out:
        print(f"  训练已启动! PID={pid}")
    else:
        print("  训练启动失败! 查看日志:")
        out, _, _ = run(ssh, "tail -20 /root/skillzero_train.log 2>/dev/null")
        print(out)
else:
    print("\n=== 环境验证失败! ===")
    print(out)

ssh.close()
