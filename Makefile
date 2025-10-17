NVCC = nvcc
CUDAPATH = /usr/local/cuda
NVCCFLAGS = -I$(CUDAPATH)/include
LFLAGS = -L$(CUDAPATH)/lib64 -lcuda -lcudart -lm
VectorAdd: VectorAdd.cu
	$(NVCC) $(NVCCFLAGS) -o VectorAdd VectorAdd.cu $(LFLAGS)
VectorMul: VectorMul.cu
	$(NVCC) $(NVCCFLAGS) -o VectorMul VectorMul.cu $(LFLAGS)
prefixSum: prefixSum.cu
	$(NVCC) $(NVCCFLAGS) -o prefixSum prefixSum.cu $(LFLAGS)