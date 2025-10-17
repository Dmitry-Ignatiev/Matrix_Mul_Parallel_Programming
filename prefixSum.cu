#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <time.h>

// CUDA kernel for prefix sum (inclusive scan)
// Each thread calculates the prefix sum up to its index (inefficient but simple)
__global__ void prefixSumKernel(int *input, int *output, int N)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < N)
  {
    int sum = 0;
    for (int i = 0; i <= tid; i++)
    {
      sum += input[i];
    }
    output[tid] = sum;
  }
}

// CPU implementation of prefix sum (inclusive scan)
void cpuPrefixSum(int *in, int *out, int N)
{
  out[0] = in[0];
  for (int i = 1; i < N; ++i)
    out[i] = out[i - 1] + in[i];
}

int main()
{
  // Repeat experiment 4 times with different parameters
  for (int test = 1; test <= 4; test++)
  {
    printf("\n============================\n");
    printf("Experiment %d\n", test);

    int N, B, T;

    // Get input sizes and configuration from user
    printf("Enter number of elements (N): ");
    scanf("%d", &N);

    printf("Enter number of blocks (B): ");
    scanf("%d", &B);

    printf("Enter number of threads per block (T): ");
    scanf("%d", &T);

    // Validate N, B, T values against GPU constraints
    if (N <= 0 || N > 1000000)
    {
      printf("Invalid N: Must be between 1 and 1,000,000.\n");
      return 1;
    }
    if (T <= 0 || T > 1024)
    {
      printf("Invalid threads per block (T): Must be between 1 and 1024.\n");
      return 1;
    }
    if (B <= 0 || B > 65535)
    {
      printf("Invalid blocks per grid (B): Must be between 1 and 65535.\n");
      return 1;
    }
    if (B * T < N)
    {
      printf("B * T (%d) is less than N (%d). Not enough threads.\n", B * T, N);
      return 1;
    }

    // Allocate memory on host
    int *h_input = (int *)malloc(N * sizeof(int));
    int *h_output = (int *)malloc(N * sizeof(int));
    int *h_cpu = (int *)malloc(N * sizeof(int));

    // Get input from user if N is small (≤ 20), otherwise generate random values
    if (N <= 20)
    {
      printf("Enter %d integers separated by space or newline:\n", N);
      for (int i = 0; i < N; ++i)
      {
        if (scanf("%d", &h_input[i]) != 1)
        {
          printf("Invalid input at index %d.\n", i);
          return 1;
        }
      }
    }
    else
    {
      // For large N, use random input in the range [0, 99]
      printf("Generating %d random integers (0–99)...\n", N);
      srand(time(NULL));
      for (int i = 0; i < N; ++i)
      {
        h_input[i] = rand() % 100;
      }

      // Print input for verification
      printf("Random input: ");
      for (int i = 0; i < N; i++)
        printf("%d ", h_input[i]);
      printf("\n");
    }

    // === CPU Execution & Timing ===
    clock_t cpu_start = clock();     // Start timing
    cpuPrefixSum(h_input, h_cpu, N); // Run prefix sum on CPU
    clock_t cpu_end = clock();       // End timing
    double cpu_time = (double)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000;

    // === GPU Memory Allocation and Copy ===
    int *d_input, *d_output;
    cudaMalloc(&d_input, N * sizeof(int));                                 // Allocate device memory for input
    cudaMalloc(&d_output, N * sizeof(int));                                // Allocate device memory for output
    cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice); // Copy input to device

    // Define CUDA kernel execution configuration
    dim3 threads(T); // Threads per block
    dim3 blocks(B);  // Blocks per grid

    // === GPU Execution & Timing using CUDA Events ===
    cudaEvent_t start, stop;
    float gpu_time;
    cudaEventCreate(&start);                                    // Create start event
    cudaEventCreate(&stop);                                     // Create stop event
    cudaEventRecord(start);                                     // Record kernel start
    prefixSumKernel<<<blocks, threads>>>(d_input, d_output, N); // Launch kernel
    cudaEventRecord(stop);                                      // Record kernel end
    cudaEventSynchronize(stop);                                 // Wait for kernel to finish
    cudaEventElapsedTime(&gpu_time, start, stop);               // Calculate elapsed time

    // Copy output from device to host
    cudaMemcpy(h_output, d_output, N * sizeof(int), cudaMemcpyDeviceToHost);

    // === Output Results ===
    printf("\n Input:       ");
    for (int i = 0; i < N; i++)
      printf("%d ", h_input[i]);

    printf("\nCPU Prefix:  ");
    for (int i = 0; i < N; i++)
      printf("%d ", h_cpu[i]);

    printf("\nGPU Prefix:  ");
    for (int i = 0; i < N; i++)
      printf("%d ", h_output[i]);

    // === Validation of GPU Result ===
    int ok = 1;
    for (int i = 0; i < N; i++)
    {
      if (h_cpu[i] != h_output[i])
      {
        ok = 0;
        printf("\nMismatch at %d: CPU=%d, GPU=%d", i, h_cpu[i], h_output[i]);
      }
    }
    if (ok)
      printf("\nGPU result matches CPU.\n");

    // === Timing Report and Speedup Calculation ===
    printf("\nCPU Time: %.3f ms\n", cpu_time);
    printf("GPU Time: %.3f ms\n", gpu_time);
    printf("Speedup: %.2fx\n", cpu_time / gpu_time);

    // === Cleanup Resources ===
    cudaFree(d_input);
    cudaFree(d_output);
    free(h_input);
    free(h_output);
    free(h_cpu);
  }

  return 0;
}
