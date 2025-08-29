## Compile

1. Please reference to https://developer.nvidia.com/cuda-gpus to find the current GPU Compute Capability and fill in the number in `cmake -B build . -DBLA_VENDOR=Intel10_64_dyn -DFAISS_ENABLE_GPU=ON -DFAISS_ENABLE_PYTHON=OFF -DCMAKE_CUDA_ARCHITECTURES="$number”`

```
1. A100 : 80
2. V100 : 70
3. T4 : 75
```

Compile cpu version: `cmake -B build . -DBLA_VENDOR=Intel10_64_dyn -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF`

2. Run `make -C build -j faiss`.

3. RUN `make -C build -j overall`.
