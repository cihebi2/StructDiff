import torch
import pickle

# 测试加载一个缓存文件
cache_path = "./structure_cache/47/4700a91858149992e3fcb988de7ed7de.pkl"

try:
    with open(cache_path, 'rb') as f:
        # 尝试用不同方式加载
        print("Testing torch.load with map_location='cpu'...")
        data = torch.load(f, map_location='cpu', weights_only=False)
        print(f"Loaded successfully! Type: {type(data)}")
        if isinstance(data, dict):
            print(f"Keys: {data.keys()}")
            for key, value in data.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: shape={value.shape}, device={value.device}")
        elif isinstance(data, torch.Tensor):
            print(f"Tensor shape: {data.shape}, device: {data.device}")
            
except Exception as e:
    print(f"Error: {e}")
    
    # 尝试pickle
    print("\nTrying with pickle...")
    with open(cache_path, 'rb') as f:
        data = pickle.load(f)
        print(f"Loaded with pickle! Type: {type(data)}")
