# Licenses and attribution

- **QEngine** provides the inference engine. Copyright (c) 2026 Krzysztof Jagus, MIT License, preserved in
  [LICENSE](LICENSE). QEmac is based on QEngine 1.7.4, upstream commit `3fe0a6b01cb8662591abeae2ae8373c5851ca6fe`.
  [QEngine](https://github.com/bpx03/QEngine)
- **intel-mac-cuda** provides the CUDA shim vendored in [third_party/intel-mac-cuda](third_party/intel-mac-cuda/README.md)
  and, separately, the kernel extension and firmware server it talks to. MIT License, in
  [third_party/intel-mac-cuda/LICENSE](third_party/intel-mac-cuda/LICENSE). [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda)
- **macuda and tinygrad** provide the shim's lineage: macuda's CUDA compatibility layer, and tinygrad's user-space
  NVIDIA driver, which libtinynv ports to C. Their MIT notices are preserved in
  [third_party/intel-mac-cuda/vendor/macuda](third_party/intel-mac-cuda/vendor/macuda/NOTICE).
  [macuda](https://github.com/Davinchy/macuda) · [tinygrad](https://github.com/tinygrad/tinygrad)
- **TinyGPU** is part of the NVIDIA enablement intel-mac-cuda builds on. [TinyGPU releases](https://github.com/tinygrad/tinygpu_releases)
- **PolyStrata-mc** provides `tools/macuda/macuda_compat.c`, the CUDA runtime and driver entry points the shim lacks (MIT). [PolyStrata](https://github.com/simplexai-labs/PolyStrata)
- **LLVM Demangle** (LLVM 20) is linked into the binaries. Apache-2.0 with LLVM Exceptions.
  [LLVM source and license](https://github.com/llvm/llvm-project/blob/main/llvm/LICENSE.TXT)

The NVIDIA CUDA Toolkit headers are fetched by `tools/macuda/build_shim.sh` from NVIDIA's Docker image under the CUDA
Toolkit EULA and are not part of this repository. The model weights are downloaded separately under their own terms.
