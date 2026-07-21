# Hi, I'm Yang Yang

I am a master's student in Computer Technology at the Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences.  
My current work and projects focus on AI infrastructure, high-performance inference, CUDA kernels, model compilation, TensorRT deployment, and multimodal RL post-training.

I use this profile to keep a concise, public overview of my work. The project repositories contain more detailed READMEs, implementation notes, and benchmark records.

[Email](mailto:yangon.0620@gmail.com) · [Public Resume](./assets/resume-public-zh_CN.pdf)

## Technical Focus

- **LLM Runtime**: vLLM, PagedAttention, KV Cache, Continuous Batching, Prefix Cache, PD separation
- **Distributed Inference**: Tensor / Pipeline / Data / Expert / Context Parallelism, MoE routing, expert load balancing
- **Inference Acceleration**: Model compilation, CUDA Graph, TensorRT, ONNX, quantization concepts, speculative decoding
- **CUDA Kernels**: GEMM, Reduce, RMSNorm, Softmax, FlashAttention concepts, PyTorch CUDA Extension
- **RL Post-training**: GRPO / Flow-GRPO, policy gradient, KL regularization, preference optimization, LoRA / PEFT

## Featured Projects

### [CUDA Kernel Learn](https://github.com/Yangon0620/CUDA-kernel-learn)

A CUDA learning and optimization project around Transformer / LLM core operators.

- Implemented and optimized CUDA C++ kernels for Softmax, Reduce, Transpose, SGEMM, RMSNorm, and FlashAttention-related concepts.
- Compared custom kernels with PyTorch and cuBLAS baselines for correctness and performance.
- Applied shared-memory tiling, register tiling, vectorized memory access, bank-conflict reduction, warp shuffle, and double-buffering ideas.
- Built a small PyTorch CUDA Extension path with CUDA Kernel, C++ / PyBind11 binding, Python call, and Autograd integration.

Representative result: FP32 SGEMM at `4096^3` reached `9.24 TFLOPS` in the local benchmark environment.

### [SAM-2 Realtime TensorRT Optimization](https://github.com/Yangon0620/sam2-realtime-tensorrt-optimization)

A real-time SAM-2 video segmentation optimization project with CPU/GPU pipeline refactoring.

- Built a SAM-2 video segmentation pipeline for multi-object tracking and downstream shell-mechanics computation.
- Separated frontend I/O and GPU inference backend with ZMQ and shared memory.
- Optimized the PyTorch compilation path by moving position encoding / RoPE-related tensors to GPU-side creation and reducing graph breaks, guard failures, recompilation, and CUDA Graph memory overwrite risks.
- Reworked mask and input post-processing: downsampled logits before thresholding, cached empty prompt tensors, and avoided redundant dtype conversions and small-kernel launches.
- Exported the static Image Encoder to TensorRT FP16 while keeping dynamic Memory Attention / Decoder modules in PyTorch Inductor, using CUDA Tensor IO Binding to reduce boundary copies.
- Optimized the CPU-side mechanics computation from both algorithm and compute paths: downsampling while preserving geometry information, plus C++ / OpenMP parallel execution.

Representative results: CPU core computation was reduced from about `238 ms` to about `5 ms`; GPU inference was reduced from `123.68 ms` to `80.35 ms` in the measured setup.

### [nano-vllm-omni-verl](https://github.com/Yangon0620/nano-vllm-omni-verl)

A lightweight PoC framework for multimodal video generation and RL post-training.

- Built a simplified Wan2.2 image-to-video omni inference framework inspired by nano-vLLM and vLLM-Omni.
- Organized the request-scheduler-runner flow for diffusion-style step execution and state management.
- Integrated a Flow-GRPO-style RL post-training path inspired by verl-omni: rollout, reward, trajectory replay, advantage / ratio / KL computation, and LoRA adapter artifact generation.
- Converted semantic / preference evaluation into reward and preference data, with SDE trajectory traces for denoise transitions and log-prob metadata.
- Used dual RTX 4090 task placement, subprocess model isolation, CPU offload, PromptCache, tensor trace offloading, and LoRA / PEFT to keep the PoC runnable under a 24GB-per-GPU memory boundary.

Representative run: one candidate generation took about `54.5 s`, with GPU0 peak memory around `11.6 GiB`.

## vLLM / Runtime Notes

I am also studying and organizing notes around vLLM-style inference systems, including:

- scheduler and model runner boundaries
- PagedAttention and KV cache block management
- continuous batching and prefix cache
- CUDA Graph replay and model compilation
- PD separation and KV transfer
- tensor / expert parallelism and MoE load balancing
- quantization and speculative decoding

These notes guide my project design, but I avoid presenting learning notes as production deployment experience.

---

## 中文简介

我目前关注 AI Infra 与高性能推理系统，主要实践方向包括 CUDA 算子优化、vLLM 推理运行时机制、模型编译与 TensorRT 部署、多模态视频生成框架，以及 Flow-GRPO / LoRA 相关的 RL 后训练闭环。

代表项目：

- [CUDA Kernel Learn](https://github.com/Yangon0620/CUDA-kernel-learn)：实现并优化 Transformer / LLM 核心算子，包括 Softmax、Reduce、Transpose、SGEMM、RMSNorm 与 FlashAttention 相关机制。
- [SAM-2 Realtime TensorRT Optimization](https://github.com/Yangon0620/sam2-realtime-tensorrt-optimization)：围绕 SAM-2 实时视频分割管线，进行 PyTorch 编译、CUDA Graph、TensorRT FP16、CPU/GPU 解耦与后端计算优化。
- [nano-vllm-omni-verl](https://github.com/Yangon0620/nano-vllm-omni-verl)：参考 nano-vLLM、vLLM-Omni 与 verl-omni，构建轻量级多模态视频生成与 Flow-GRPO 风格 RL 后训练 PoC。

公开版简历：[resume-public-zh_CN.pdf](./assets/resume-public-zh_CN.pdf)
