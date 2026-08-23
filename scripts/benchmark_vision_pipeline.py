import time
import argparse

def simulate_pipeline_latency(frames=100, target_fps=30):
    frame_times = []
    for i in range(frames):
        start = time.perf_counter()
        # Simulated YOLO inference + IoU tracker
        time.sleep(0.018) # ~18ms latency
        elapsed = time.perf_counter() - start
        frame_times.append(elapsed)
        
    avg_latency = sum(frame_times) / len(frame_times) * 1000
    fps = 1000 / avg_latency
    print(f'Processed {frames} frames.')
    print(f'Average Inference Latency: {avg_latency:.2f} ms')
    print(f'Throughput: {fps:.1f} FPS (Target: {target_fps} FPS)')

if __name__ == '__main__':
    simulate_pipeline_latency()
