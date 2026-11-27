import torch


def main():
    print(f"PyTorch 版本：{torch.__version__}")
    print(f"CUDA 版本：{torch.version.cuda}")
    print(f"CUDA 是否可用：{torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise SystemExit("测试失败：当前 PyTorch 无法使用 GPU。")

    device_id = torch.cuda.current_device()
    print(f"GPU 数量：{torch.cuda.device_count()}")
    print(f"当前 GPU：{torch.cuda.get_device_name(device_id)}")

    # 在 GPU 上计算矩阵乘法，每个结果元素都应为 1024
    a = torch.ones((1024, 1024), device=f"cuda:{device_id}")
    result = a @ a
    torch.cuda.synchronize()

    print(f"结果所在设备：{result.device}")
    print(f"计算结果示例：{result[0, 0].item()}，预期：1024.0")

    if not torch.all(result == 1024).item():
        raise RuntimeError("测试失败：GPU 计算结果不符合预期。")

    print("测试通过：GPU 分配显存、矩阵运算及结果校验均正常。")


if __name__ == "__main__":
    main()