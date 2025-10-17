#include <stdio.h>
#include <omp.h>
int main(int argc, char *argv[]) {
  double D[1000];
  for (int i = 0; i < 1000; i++) {
    D[i] = i * 1.0;
  }
  omp_get_num_threads(8);
#pragma omp parallel
{
int i; double sum = 0;
for (i=0; i<1000; i++)
sum += D[i];
printf("Thread %d computes %f\n", omp_get_thread_num(), sum);
}
}