// Included first in every QEngine source of the macuda build (tools/macuda/hostcc.sh). Clang compiles the .cu files
// host-only and takes their device code from nvcc's fatbin, but it still checks device function bodies: these give
// the load/store cache intrinsics clang's host pass does not declare (nvcc's sm_32_intrinsics) a declaration.
#pragma once
#if defined(__CUDA__) && !defined(__CUDA_ARCH__)
template <class T> __device__ T __ldcg(const T*);
template <class T> __device__ T __ldca(const T*);
template <class T> __device__ T __ldcs(const T*);
template <class T> __device__ T __ldlu(const T*);
template <class T> __device__ T __ldcv(const T*);
template <class T> __device__ void __stcg(T*, T);
template <class T> __device__ void __stcs(T*, T);
template <class T> __device__ void __stwb(T*, T);
template <class T> __device__ void __stwt(T*, T);
#endif
