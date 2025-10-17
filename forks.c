#include <stdio.h>
#include <omp.h>

int main() {
    int num_subintervals = 10000000;
    int chunk_size = 1000;
    double subinterval = 1.0 / num_subintervals;
    double total_area = 0.0;

    for (int start = 1; start <= num_subintervals; start += chunk_size) {
        int end = start + chunk_size - 1;
        if (end > num_subintervals) end = num_subintervals;

        double partial_area = 0.0;

        #pragma omp parallel for reduction(+:partial_area)
        for (int i = start; i <= end; i++) {
            double x = (i - 0.5) * subinterval;
            partial_area += 4.0 / (1.0 + x * x);
        }

        total_area += partial_area;
        printf("Partial sum after %d elements: %.15f\n", end, total_area * subinterval);
    }

    printf("Final approximation of pi: %.15f\n", total_area * subinterval);

    return 0;
}
