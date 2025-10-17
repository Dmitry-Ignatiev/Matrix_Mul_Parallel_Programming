#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <time.h>

// קרנל CUDA לכפל מטריצות
__global__ void matMulGPU(int *A, int *B, int *C, int N)
{
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < N && col < N)
  {
    int sum = 0;
    for (int k = 0; k < N; ++k)
      sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
  }
}

// מימוש CPU לכפל מטריצות
void matMulCPU(int *A, int *B, int *C, int N)
{
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
    {
      int sum = 0;
      for (int k = 0; k < N; k++)
        sum += A[i * N + k] * B[k * N + j];
      C[i * N + j] = sum;
    }
}

// השוואת מטריצות
int compare(int *A, int *B, int N)
{
  for (int i = 0; i < N * N; i++)
    if (A[i] != B[i])
      return 0;
  return 1;
}

int main()
{
  for (int test = 1; test <= 4; test++)
  {
    printf("\n============================\n");
    printf("Experiment %d\n", test);

    int N, B, T;

    // קלט מקלדת
    printf("Enter matrix size N (NxN): ");
    scanf("%d", &N);

    printf("Enter blocks per grid dimension (B): ");
    scanf("%d", &B);

    printf("Enter threads per block dimension (T): ");
    scanf("%d", &T);

    // בדיקות תקינות קלט בהתאם למגבלות GPU
    if (N <= 0 || N > 10000)
    {
      printf("Invalid N. Must be 1 to 10000.\n");
      return 1;
    }
    if (T <= 0 || T > 1024)
    {
      printf("Invalid threads per block (T). Must be 1 to 1024.\n");
      return 1;
    }
    if (B <= 0 || B > 65535)
    {
      printf("Invalid blocks per grid (B). Must be 1 to 65535.\n");
      return 1;
    }

    // אין צורך לבדוק B*T < N כי אנחנו מחשבים בלוקים לפי גודל N ו-T

    size_t bytes = N * N * sizeof(int);

    // הקצאת זיכרון מארח
    int *A = (int *)malloc(bytes);
    int *Bmat = (int *)malloc(bytes);
    int *C_cpu = (int *)malloc(bytes);
    int *C_gpu = (int *)malloc(bytes);

    // אתחול המטריצות
    for (int i = 0; i < N * N; i++)
    {
      A[i] = i % 10;
      Bmat[i] = (i + 1) % 10;
    }

    // חישוב CPU עם תזמון
    clock_t cpu_start = clock();
    matMulCPU(A, Bmat, C_cpu, N);
    clock_t cpu_end = clock();
    double cpu_time = (double)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000;

    // הקצאת זיכרון במכשיר
    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    // העברת מידע למכשיר
    cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, Bmat, bytes, cudaMemcpyHostToDevice);

    // הגדרת מבנה ההשקה - חישוב בלוקים לפי N ו-T
    dim3 threadsPerBlock(T, T);
    dim3 numBlocks((N + T - 1) / T, (N + T - 1) / T);

    // יצירת אירועים לתזמון CUDA
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // מדידת זמן ההפעלה הראשונה של הקרנל
    cudaEventRecord(start);
    matMulGPU<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
      printf("CUDA kernel launch error: %s\n", cudaGetErrorString(err));
      return 1;
    }

    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float first_kernel_time = 0;
    cudaEventElapsedTime(&first_kernel_time, start, stop);
    printf("First kernel launch time: %.3f ms\n", first_kernel_time);

    // מדידת זמן ממוצע להרצת הקרנל (למעט ההפעלה הראשונה)
    int repeat = 10;
    float total_time = 0;
    for (int i = 0; i < repeat; i++)
    {
      cudaEventRecord(start);
      matMulGPU<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);

      cudaError_t err2 = cudaGetLastError();
      if (err2 != cudaSuccess)
      {
        printf("CUDA kernel launch error on repeat %d: %s\n", i, cudaGetErrorString(err2));
        return 1;
      }

      cudaDeviceSynchronize();
      cudaEventRecord(stop);
      cudaEventSynchronize(stop);

      float time = 0;
      cudaEventElapsedTime(&time, start, stop);
      total_time += time;
    }
    float avg_kernel_time = total_time / repeat;
    printf("Average kernel time over %d runs (excluding first): %.3f ms\n", repeat, avg_kernel_time);

    // העברת תוצאה למארח
    cudaMemcpy(C_gpu, d_C, bytes, cudaMemcpyDeviceToHost);

    // בדיקת תקינות התוצאה
    int result = compare(C_cpu, C_gpu, N);
    printf("Validation result: %s\n", result ? "PASSED" : "FAILED");

    // הצגת חלק מהמטריצה
    printf("Sample of GPU result:\n");
    for (int i = 0; i < (N < 4 ? N : 4); i++)
    {
      for (int j = 0; j < (N < 4 ? N : 4); j++)
        printf("%4d ", C_gpu[i * N + j]);
      printf("\n");
    }

    // הצגת תזמוני ריצה וגורם מהירות
    printf("CPU time: %.3f ms\n", cpu_time);
    printf("GPU average time: %.3f ms\n", avg_kernel_time);
    printf("Speedup factor: %.2fx\n", cpu_time / avg_kernel_time);

    // שחרור זיכרון
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(A);
    free(Bmat);
    free(C_cpu);
    free(C_gpu);
  }

  return 0;
}
