#!/usr/bin/env python3
"""
SkillZero 自迭代训练编排脚本
从Windows本地通过paramiko连接AutoDL远程实例:
1. 检查安装是否完成
2. 上传SkillZero代码
3. 上传训练脚本
4. 启动训练
5. 监控训练进度
6. 训练完成后收集结果
"""
import paramiko
import os
import sys
import time
import json
import stat

# === 配置 ===
SSH_HOST = "connect.westd.seetacloud.com"
SSH_PORT = 35569
SSH_USER = "root"
SSH_PASS = "UBveK3rbMuTB"

LOCAL_SKILLZERO = r"D:\code\SkillZero"
REMOTE_SKILLZERO = "/root/SkillZero"
TRAIN_SCRIPT_LOCAL = os.path.join(LOCAL_SKILLZERO, "scripts", "self_evolution_train.sh")
TRAIN_SCRIPT_REMOTE = "/root/SkillZero/scripts/self_evolution_train.sh"

def ssh_connect():
    """建立SSH连接"""
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, password=SSH_PASS, timeout=30)
    return ssh

def run_cmd(ssh, cmd, timeout=300):
    """执行远程命令并返回输出"""
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode().strip()
    err = stderr.read().decode().strip()
    code = stdout.channel.recv_exit_status()
    return out, err, code

def check_install_done(ssh):
    """检查安装脚本是否完成"""
    out, err, code = run_cmd(ssh, "tail -5 /root/install_v2.log 2>/dev/null")
    if "INSTALL_COMPLETE" in out:
        return True, out
    if "INSTALL_FAILED" in out:
        return False, f"安装失败: {out}"
    # 检查进程是否还在运行
    out2, _, _ = run_cmd(ssh, "ps aux | grep install_v2.sh | grep -v grep")
    if out2:
        return False, f"安装仍在进行中: {out[-100:]}"
    # 进程不在了但没标记完成，检查是否成功
    out3, _, _ = run_cmd(ssh, "conda run -n skillzero --no-banner python -c 'import torch; print(torch.__version__, torch.cuda.is_available())' 2>/dev/null")
    if "True" in out3:
        return True, f"PyTorch已就绪: {out3}"
    return False, f"安装状态不明: {out[-100:]}"

def upload_directory(sftp, local_dir, remote_dir, exclude=None):
    """递归上传目录"""
    if exclude is None:
        exclude = {'.git', '__pycache__', '.pytest_cache', 'node_modules', '.mypy_cache',
                   '*.pyc', '.eggs', '*.egg-info', 'dist', 'build', '.venv', 'checkpoints', 'log'}
    
    # 创建远程目录
    try:
        sftp.stat(remote_dir)
    except FileNotFoundError:
        sftp.mkdir(remote_dir)
    
    for item in os.listdir(local_dir):
        # 检查排除项
        skip = False
        for ex in exclude:
            if ex.startswith('*'):
                if item.endswith(ex[1:]):
                    skip = True
                    break
            elif item == ex:
                skip = True
                break
        if skip:
            continue
        
        local_path = os.path.join(local_dir, item)
        remote_path = remote_dir + "/" + item
        
        if os.path.isfile(local_path):
            # 跳过大文件
            size = os.path.getsize(local_path)
            if size > 50 * 1024 * 1024:  # 50MB
                print(f"  SKIP (too large): {local_path} ({size/1024/1024:.1f}MB)")
                continue
            print(f"  UPLOAD: {local_path}")
            sftp.put(local_path, remote_path)
        elif os.path.isdir(local_path):
            upload_directory(sftp, local_path, remote_path, exclude)

def main():
    print("=" * 60)
    print("SkillZero 自迭代训练编排")
    print("=" * 60)
    
    # Step 0: 连接
    print("\n[Step 0] 连接远程实例...")
    ssh = ssh_connect()
    print("SSH连接成功!")
    
    # Step 1: 检查安装
    print("\n[Step 1] 检查安装状态...")
    for attempt in range(60):  # 最多等60分钟
        done, msg = check_install_done(ssh)
        if done:
            print(f"安装完成! {msg}")
            break
        else:
            if attempt == 0:
                print(f"安装未完成，等待中... ({msg[:80]})")
            time.sleep(60)
    else:
        print("安装超时! 检查日志:")
        out, _, _ = run_cmd(ssh, "tail -20 /root/install_v2.log 2>/dev/null")
        print(out)
        ssh.close()
        return
    
    # Step 2: 验证环境
    print("\n[Step 2] 验证训练环境...")
    out, err, code = run_cmd(ssh, "conda run -n skillzero --no-banner python -c \"import torch; print(f'PyTorch:{torch.__version__} CUDA:{torch.cuda.is_available()} GPUs:{torch.cuda.device_count()}')\" 2>/dev/null")
    print(f"  {out}")
    
    out, err, code = run_cmd(ssh, "conda run -n skillzero --no-banner python -c 'import vllm; print(f\"vLLM:{vllm.__version__}\")' 2>/dev/null")
    print(f"  {out}")
    
    out, err, code = run_cmd(ssh, "conda run -n skillzero --no-banner python -c 'import flash_attn; print(f\"FlashAttn:{flash_attn.__version__}\")' 2>/dev/null")
    print(f"  {out}")
    
    # Step 3: 上传SkillZero代码
    print("\n[Step 3] 上传SkillZero代码到远程实例...")
    sftp = ssh.open_sftp()
    
    # 检查远程是否已有代码
    out, _, _ = run_cmd(ssh, f"ls {REMOTE_SKILLZERO}/setup.py 2>/dev/null")
    if "setup.py" in out:
        print("  远程已有SkillZero代码，跳过上传")
    else:
        print(f"  上传 {LOCAL_SKILLZERO} -> {REMOTE_SKILLZERO}")
        upload_directory(sftp, LOCAL_SKILLZERO, REMOTE_SKILLZERO)
        print("  上传完成!")
    
    # 上传训练脚本（总是覆盖）
    print(f"\n  上传训练脚本: {TRAIN_SCRIPT_LOCAL}")
    sftp.put(TRAIN_SCRIPT_LOCAL, TRAIN_SCRIPT_REMOTE)
    
    sftp.close()
    
    # Step 4: 安装SkillZero包
    print("\n[Step 4] 安装SkillZero Python包...")
    out, err, code = run_cmd(ssh, f"conda run -n skillzero --no-banner pip install -e {REMOTE_SKILLZERO} 2>&1 | tail -5", timeout=300)
    if code == 0:
        print(f"  SkillZero安装成功: {out}")
    else:
        print(f"  SkillZero安装可能有警告: {out}")
        print(f"  stderr: {err[:200]}")
    
    # Step 5: 下载ALFWorld数据
    print("\n[Step 5] 下载ALFWorld数据...")
    out, err, code = run_cmd(ssh, "conda run -n skillzero --no-banner alfworld-download -f 2>&1 | tail -3", timeout=120)
    print(f"  {out}")
    
    # Step 6: 启动训练
    print("\n[Step 6] 启动SkillZero自迭代训练!")
    print("  训练将在后台运行，预计3-5小时")
    
    # 用nohup后台运行
    cmd = f"cd {REMOTE_SKILLZERO} && nohup conda run -n skillzero --no-banner bash scripts/self_evolution_train.sh > /root/skillzero_train.log 2>&1 & echo $!"
    out, err, code = run_cmd(ssh, cmd)
    pid = out.strip().split('\n')[-1]
    print(f"  训练进程PID: {pid}")
    
    # 等几秒确认进程启动
    time.sleep(5)
    out, _, _ = run_cmd(ssh, f"ps -p {pid} -o pid,etime,cmd --no-headers 2>/dev/null")
    if out:
        print(f"  进程已启动: {out}")
    else:
        print("  WARNING: 进程可能未启动，检查日志:")
        out, _, _ = run_cmd(ssh, "tail -20 /root/skillzero_train.log 2>/dev/null")
        print(out)
        ssh.close()
        return
    
    # Step 7: 监控训练进度
    print("\n[Step 7] 监控训练进度 (每5分钟检查一次)...")
    print("  按 Ctrl+C 停止监控（训练继续在远程运行）")
    
    try:
        last_size = 0
        while True:
            time.sleep(300)  # 5分钟
            
            # 检查进程是否还在
            out, _, _ = run_cmd(ssh, f"ps -p {pid} --no-headers 2>/dev/null")
            if not out:
                print(f"\n  训练进程已结束!")
                break
            
            # 检查训练日志大小变化
            out, _, _ = run_cmd(ssh, "wc -c /root/skillzero_train.log 2>/dev/null")
            current_size = int(out.split()[0]) if out.split() else 0
            
            # 获取最新几行
            out, _, _ = run_cmd(ssh, "tail -3 /root/skillzero_train.log 2>/dev/null")
            elapsed = time.strftime('%H:%M:%S', time.gmtime(time.time() - time.time()))
            print(f"  [{time.strftime('%H:%M:%S')}] 训练进行中... 日志大小: {current_size/1024/1024:.1f}MB")
            if out:
                # 只打印关键信息行
                for line in out.split('\n'):
                    if any(k in line.lower() for k in ['reward', 'step', 'epoch', 'train', 'val', 'skill', 'error', 'step']):
                        print(f"    {line[:120]}")
            
            last_size = current_size
            
    except KeyboardInterrupt:
        print("\n  监控已停止（训练仍在远程运行）")
    
    # Step 8: 检查训练结果
    print("\n[Step 8] 检查训练结果...")
    out, _, _ = run_cmd(ssh, "cat /root/SkillZero/log/TRAINING_DONE 2>/dev/null")
    if "COMPLETED" in out:
        print(f"  训练已完成! {out}")
    else:
        out, _, _ = run_cmd(ssh, "tail -5 /root/SkillZero/log/skillzero_alfworld_text_3b_2gpu.log 2>/dev/null")
        print(f"  训练日志末尾: {out}")
    
    # 检查checkpoint
    out, _, _ = run_cmd(ssh, "find /root/SkillZero/checkpoints -name 'actor' -type d 2>/dev/null | head -3")
    if out:
        print(f"  Checkpoints: {out}")
    
    # 检查技能报告
    out, _, _ = run_cmd(ssh, "ls -la /root/SkillZero/log/skill_report_*.md 2>/dev/null")
    if out:
        print(f"  技能报告: {out}")
    
    # 显示GPU使用
    out, _, _ = run_cmd(ssh, "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null")
    print(f"  GPU状态: {out}")
    
    print("\n" + "=" * 60)
    print("SkillZero 自迭代训练编排完成!")
    print("后续步骤:")
    print("  1. 查看训练日志: tail -f /root/skillzero_train.log")
    print("  2. 下载checkpoint到本地进行技能提炼")
    print("  3. 将提炼的技能部署到Hermes")
    print("=" * 60)
    
    ssh.close()

if __name__ == "__main__":
    main()
