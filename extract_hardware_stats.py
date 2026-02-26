"""
Extract hardware usage statistics from training logs
"""
import re
import json
from pathlib import Path

def extract_gpu_memory(log_file):
    """Extract GPU memory usage from training logs"""
    gpu_mem_pattern = r'(\d+)/(\d+)\s+(\d+\.\d+)G'
    
    gpu_memory = []
    
    with open(log_file, 'r') as f:
        for line in f:
            match = re.search(gpu_mem_pattern, line)
            if match:
                epoch = int(match.group(1))
                gpu_gb = float(match.group(3))
                gpu_memory.append({'epoch': epoch, 'gpu_memory_gb': gpu_gb})
    
    if gpu_memory:
        avg_mem = sum(g['gpu_memory_gb'] for g in gpu_memory) / len(gpu_memory)
        max_mem = max(g['gpu_memory_gb'] for g in gpu_memory)
        min_mem = min(g['gpu_memory_gb'] for g in gpu_memory)
        
        return {
            'average_gb': round(avg_mem, 2),
            'max_gb': round(max_mem, 2),
            'min_gb': round(min_mem, 2),
            'samples': len(gpu_memory)
        }
    
    return None

def extract_training_speed(log_file):
    """Extract training speed (iterations/second)"""
    speed_pattern = r'(\d+\.\d+)it/s'
    
    speeds = []
    
    with open(log_file, 'r') as f:
        for line in f:
            matches = re.findall(speed_pattern, line)
            for match in matches:
                speeds.append(float(match))
    
    if speeds:
        return {
            'average_it_per_sec': round(sum(speeds) / len(speeds), 2),
            'max_it_per_sec': round(max(speeds), 2),
            'min_it_per_sec': round(min(speeds), 2)
        }
    
    return None

def main():
    print("="*80)
    print("EXTRACTING HARDWARE USAGE STATISTICS")
    print("="*80)
    
    models = {
        'YOLOv8n': 'training.log',
        'RT-DETR-l': 'rtdetr_training.log', 
        'YOLOv13n': 'yolov13_training.log'
    }
    
    results = {}
    
    for model_name, log_file in models.items():
        print(f"\n{model_name}:")
        
        if not Path(log_file).exists():
            print(f"  ⚠️ Log file not found: {log_file}")
            continue
        
        gpu_stats = extract_gpu_memory(log_file)
        speed_stats = extract_training_speed(log_file)
        
        if gpu_stats:
            print(f"  GPU Memory: {gpu_stats['average_gb']} GB avg, {gpu_stats['max_gb']} GB peak")
        
        if speed_stats:
            print(f"  Training Speed: {speed_stats['average_it_per_sec']} it/s avg")
        
        results[model_name] = {
            'gpu_memory': gpu_stats,
            'training_speed': speed_stats
        }
    
    # Save to JSON
    with open('hardware_usage_stats.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*80)
    print("✓ Stats saved to: hardware_usage_stats.json")
    print("="*80)

if __name__ == '__main__':
    main()
