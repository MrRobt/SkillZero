import paramiko
import time

SSH_HOST = "connect.westd.seetacloud.com"
SSH_PORT = 35569
SSH_USER = "root"
SSH_PASS = "UBveK3rbMuTB"

def ssh_connect():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS, timeout=30)
    return ssh

def run(ssh, cmd, timeout=1800):
    """Execute remote command with extended timeout"""
    try:
        stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode().strip()
        err = stderr.read().decode().strip()
        code = stdout.channel.recv_exit_status()
        return out, err, code
    except Exception as e:
        return "", str(e), -1

def run_bg(ssh, cmd):
    """Run command in background on remote, return PID"""
    full_cmd = f"nohup bash -c '{cmd}' > /root/bg_task.log 2>&1 & echo $!"
    stdin, stdout, stderr = ssh.exec_command(full_cmd, timeout=30)
    return stdout.read().decode().strip().split('\n')[-1]

# === Step 1: 修复PyTorch ===
print("=== Step 1: 修复PyTorch (后台) ===")
ssh = ssh_connect()
pid = run_bg(ssh, """
source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && \
pip uninstall torch torchvision torchaudio -y 2>/dev/null && \
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 && \
echo 'PYTORCH_DONE' >> /root/bg_task.log
""")
print(f"  PID: {pid}")
ssh.close()

# 等PyTorch下载完成（约5-10分钟）
print("  等待PyTorch安装（5-10分钟）...")
for i in range(30):
    time.sleep(30)
    try:
        ssh = ssh_connect()
        out, _, _ = run(ssh, "grep PYTORCH_DONE /root/bg_task.log 2>/dev/null")
        if "PYTORCH_DONE" in out:
            print("  PyTorch安装完成!")
            ssh.close()
            break
        # 检查是否还在运行
        out2, _, _ = run(ssh, f"ps -p {pid} --no-headers 2>/dev/null")
        if not out2:
            print("  进程已退出，检查结果...")
            out3, _, _ = run(ssh, "tail -3 /root/bg_task.log")
            print(f"  {out3}")
            ssh.close()
            break
        if i % 4 == 0:
            out4, _, _ = run(ssh, "tail -1 /root/bg_task.log 2>/dev/null")
            print(f"  [{i*30}s] {out4[-80:]}")
        ssh.close()
    except:
        pass

# === Step 2: 安装其余依赖 ===
print("\n=== Step 2: 安装其余依赖 (后台) ===")
ssh = ssh_connect()
pid = run_bg(ssh, """
source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && \
pip install 'transformers>=4.53.2,<4.58' && \
pip install vllm==0.10.0 && \
pip install flash-attn==2.7.4.post1 --no-build-isolation && \
cd /root/SkillZero && pip install -e . && \
alfworld-download -f && \
echo 'ALL_DEPS_DONE' >> /root/bg_task.log
""")
print(f"  PID: {pid}")
ssh.close()

# 等所有依赖安装（约20-40分钟，含Flash Attention编译）
print("  等待所有依赖安装（20-40分钟）...")
for i in range(80):
    time.sleep(30)
    try:
        ssh = ssh_connect()
        out, _, _ = run(ssh, "grep ALL_DEPS_DONE /root/bg_task.log 2>/dev/null")
        if "ALL_DEPS_DONE" in out:
            print("  所有依赖安装完成!")
            ssh.close()
            break
        out2, _, _ = run(ssh, f"ps -p {pid} --no-headers 2>/dev/null")
        if not out2:
            out3, _, _ = run(ssh, "tail -5 /root/bg_task.log 2>/dev/null")
            print(f"  进程退出. 最后输出: {out3[-200:]}")
            ssh.close()
            break
        if i % 6 == 0:
            out4, _, _ = run(ssh, "tail -1 /root/bg_task.log 2>/dev/null")
            print(f"  [{i*30}s] {out4[-80:]}")
        ssh.close()
    except:
        pass

# === Step 3: 验证 + 启动训练 ===
print("\n=== Step 3: 验证环境 + 启动训练 ===")
ssh = ssh_connect()
out, err, code = run(ssh, """source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && python -c "
import torch; print(f'PyTorch:{torch.__version__} CUDA:{torch.cuda.is_available()} GPUs:{torch.cuda.device_count()}')
try: import vllm; print(f'vLLM:{vllm.__version__}')
except: print('vLLM:MISSING')
try: import flash_attn; print(f'FlashAttn:{flash_attn.__version__}')
except: print('FlashAttn:MISSING')
try: import transformers; print(f'Transformers:{transformers.__version__}')
except: print('Transformers:MISSING')
try: import alfworld; print('ALFWorld:OK')
except: print('ALFWorld:MISSING')
try: from verl.trainer.main_ppo import main; print('veRL:OK')
except Exception as e: print(f'veRL:{e}')
" """, timeout=30)
print(f"  验证结果:\n{out}")

if "PyTorch:2.6.0" in out and "veRL:OK" in out:
    print("\n  环境OK! 准备数据+启动训练...")
    # 准备数据
    out, _, _ = run(ssh, """source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && cd /root/SkillZero && python -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size 128 2>&1 | tail -5""", timeout=120)
    print(f"  数据: {out}")
    
    # 后台启动训练
    pid = run_bg(ssh, """
source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && \
cd /root/SkillZero && bash scripts/self_evolution_train.sh
""")
    print(f"  训练PID: {pid}")
    time.sleep(5)
    out, _, _ = run(ssh, f"ps -p {pid} --no-headers 2>/dev/null")
    if out:
        print(f"  训练已启动! PID={pid}")
        print(f"  监控: tail -f /root/bg_task.log")
    else:
        out, _, _ = run(ssh, "tail -10 /root/bg_task.log")
        print(f"  启动失败: {out}")
else:
    print(f"\n  环境不完整! 查看上方输出")

ssh.close()
