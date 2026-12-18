# 推理计时用的包装：把 CPU 上的历史帧拷到 GPU，跑模型，再把预测拷回 CPU。
import torch


class HostTrajectoryForecast:
    def __init__(self, model, history_cpu):
        torch.set_float32_matmul_precision('highest')
        self.model = model.eval()
        self.pinned_input = torch.empty_like(history_cpu, pin_memory=True)
        self.device_input = history_cpu.cuda()
        with torch.inference_mode():
            prediction = self.model(self.device_input)
            reserve = [torch.empty_like(prediction, device='cpu', pin_memory=True) for _ in range(4)]
        torch.cuda.synchronize()
        del reserve

    @torch.inference_mode()
    def __call__(self, history_cpu):
        self.pinned_input.copy_(history_cpu)
        self.device_input.copy_(self.pinned_input, non_blocking=True)
        prediction = self.model(self.device_input)
        with torch.inference_mode(False):
            output = torch.empty_like(prediction, device='cpu', pin_memory=True)
        output.copy_(prediction, non_blocking=True)
        torch.cuda.synchronize()
        return output
