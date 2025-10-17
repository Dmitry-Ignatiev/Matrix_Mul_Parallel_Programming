#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>

#define N 512

__global__ void add(int *a, int *b, int *c)
{
  int i = blockIdx.x;
  if (i < N)
    c[i] = a[i] + b[i];
}

void fill_random(int *arr, int n)
{
  for (int i = 0; i < n; i++)
    arr[i] = rand() % 100;
}

int main(void)
{
  int *a, *b, *c;       // host arrays
  int *d_a, *d_b, *d_c; // device arrays
  int size = N * sizeof(int);

  // Allocate host memory
  a = (int *)malloc(size);
  b = (int *)malloc(size);
  c = (int *)malloc(size);

  // Fill host arrays
  fill_random(a, N);
  fill_random(b, N);

  // Allocate device memory
  cudaMalloc((void **)&d_a, size);
  cudaMalloc((void **)&d_b, size);
  cudaMalloc((void **)&d_c, size);

  // Copy inputs to device
  cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

  // Launch kernel (N blocks, 1 thread each)
  add<<<N, 1>>>(d_a, d_b, d_c);

  // Copy result back to host
  cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

  // Print device info
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  printf("Device name: %s\n", prop.name);
  printf("Compute capability: %d.%d\n", prop.major, prop.minor);

  // Cleanup
  free(a);
  free(b);
  free(c);
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  return 0;
}
