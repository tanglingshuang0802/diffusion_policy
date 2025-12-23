import sys
import os
import torch
import dill
import hydra
from omegaconf import OmegaConf
import numpy as np

# 允许加载 checkpoint 中的自定义类
sys.path.append(os.getcwd())

# 防止重复初始化 Hydra
try:
    hydra.initialize(version_base=None, config_path=".")
except:
    pass

def load_model_and_dataset(ckpt_path, device='cuda:0'):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint文件不存在！路径：{ckpt_path}")
    
    print(f"Loading checkpoint from: {ckpt_path}")
    
    # 1. 加载 Payload（强制把权重先移到CPU，再转到指定设备）
    try:
        payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill, map_location='cpu')
    except Exception as e:
        raise RuntimeError(f"加载Checkpoint失败！错误：{e}")
    
    cfg = payload['cfg']
    print(f"Loaded config for task: {cfg.task.name}") 
    
    # 2. 实例化 Workspace
    try:
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg)
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    except Exception as e:
        raise RuntimeError(f"实例化Workspace失败！错误：{e}")
    
    # 3. 获取 Policy（强制移到指定设备）
    if cfg.training.use_ema:
        try:
            policy = workspace.ema_model
            print("Using EMA model for inference.")
        except AttributeError:
            policy = workspace.model
            print("EMA model not found, using standard model.")
    else:
        policy = workspace.model
    
    # 关键修改1：确保模型所有参数都移到GPU
    policy = policy.to(device)
    for param in policy.parameters():
        param.requires_grad = False
    policy.eval()
    
    # 4. 实例化 Dataset
    try:
        dataset = hydra.utils.instantiate(cfg.task.dataset)
    except Exception as e:
        raise RuntimeError(f"实例化Dataset失败！错误：{e}")
    
    # 5. 设置 Normalizer
    if hasattr(dataset, 'get_normalizer'):
        normalizer = dataset.get_normalizer()
        policy.set_normalizer(normalizer)
        print("Normalizer set successfully")
    else:
        print("Warning: Dataset无get_normalizer方法")
    
    return policy, dataset, cfg

def run_inference():
    # 你的 Checkpoint 路径
    ckpt_path = "data/outputs/2025.12.23/00.31.03_train_diffusion_unet_hybrid_pusht_image/train_2/checkpoints/epoch=0550-test_mean_score=0.852.ckpt"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    try:
        policy, dataset, cfg = load_model_and_dataset(ckpt_path, device)
    except Exception as e:
        print(f"Critical Error: {e}")
        return
    
    # --- 获取样本 ---
    sample_idx = 0 
    try:
        raw_batch = dataset[sample_idx]
        print(f"Successfully loaded sample {sample_idx}")
    except Exception as e:
        print(f"无法从数据集加载样本：{e}")
        return

    # --- 数据预处理（核心修复：确保所有张量强制移到GPU）---
    obs_dict = raw_batch['obs']
    input_obs = {}
    for key, value in obs_dict.items():
        # 关键修改2：统一处理numpy/tensor，强制移到指定设备
        if isinstance(value, np.ndarray):
            tensor_val = torch.tensor(value, dtype=torch.float32, device=device)
        elif isinstance(value, torch.Tensor):
            tensor_val = value.to(device, dtype=torch.float32)
        else:
            print(f"跳过非张量类型：{key}")
            continue
        # 增加 Batch 维度
        tensor_val = tensor_val.unsqueeze(0) 
        # 关键修改3：打印张量设备，验证是否在GPU
        print(f"Input {key} shape: {tensor_val.shape}, device: {tensor_val.device}")
        input_obs[key] = tensor_val

    print("\nRunning inference...")
    # 打印模型前两个参数的设备
    first_param = next(policy.parameters())
    print(f"Model parameter device: {first_param.device}, dtype: {first_param.dtype}")
    
    # 打印输入数据
    for k, v in input_obs.items():
        print(f"Input {k} device: {v.device}, dtype: {v.dtype}")
    with torch.no_grad():
        try:
            result = policy.predict_action(input_obs)
        except Exception as e:
            print(f"推理失败：{e}")
            return
    
    pred_action = result['action_pred']
    action_numpy = pred_action[0].cpu().numpy()
    
    print("\n=== 预测结果 (前5步) ===")
    print(action_numpy[:5])
    
    # 对比 Ground Truth
    gt_action = raw_batch['action']
    print("\n=== 真实动作 (前5步) ===")
    print(gt_action[:5])
    
    # 计算误差
    mse = np.mean((action_numpy[:len(gt_action)] - gt_action)**2)
    print(f"\n整体 MSE 误差: {mse:.6f}")

if __name__ == "__main__":
    # 验证CUDA是否可用
    if torch.cuda.is_available():
        print(f"CUDA可用，GPU名称：{torch.cuda.get_device_name(0)}")
    else:
        print("CUDA不可用，使用CPU")
    run_inference()