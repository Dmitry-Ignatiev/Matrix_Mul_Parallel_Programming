#include <stdio.h>
#include <omp.h>

#define X 32
#define Y 7
#define Z 8
#define NUM_THREADS X*Y*Z

int main() {
    int D3[X][Y][Z];
    int global_sum = 0;
    int thread_sums[NUM_THREADS] = {0};

    // מדידת זמן התחלה
    double start_time = omp_get_wtime();

    // הדפסת כמות התהליכונים בפועל
    #pragma omp parallel num_threads(NUM_THREADS)
    {
        #pragma omp single
        printf("Running with %d threads\n", omp_get_num_threads());
    }

    // אתחול וסכימה מקבילית של המטריצה
    #pragma omp parallel for collapse(2) num_threads(NUM_THREADS)
    for (int j = 0; j < Y; j++) {
        for (int k = 0; k < Z; k++) {
            int thread_id = omp_get_thread_num();
            int local_sum = 0;

            for (int i = 0; i < X; i++) {
                D3[i][j][k] = i + j + k;
                local_sum += D3[i][j][k];

                // הדפסת ערכים לדוגמה
                if (i == 0 && j < 4 && k < 3) {
                    printf("[Thread %d] D3[%d][%d][%d] = %d\n",
                           thread_id, i, j, k, D3[i][j][k]);
                }
            }

            // עדכון סכום חלקי בצורה אטומית
            if (thread_id < NUM_THREADS) {
                #pragma omp atomic
                thread_sums[thread_id] += local_sum;
            }
        }
    }

    // סכימה כוללת
    for (int t = 0; t < NUM_THREADS; t++) {
        printf("Thread %d sum = %d\n", t, thread_sums[t]);
        global_sum += thread_sums[t];
    }

    printf("Global sum of all D3 = %d\n", global_sum);

    // הדפסת דוגמית
    printf("Sample values at D3[0][0..3][0..2]:\n");
    for (int j = 0; j < 4; j++) {
        for (int k = 0; k < 3; k++) {
            printf("D3[0][%d][%d] = %d\n", j, k, D3[0][j][k]);
        }
    }

    // מדידת זמן סיום
    double end_time = omp_get_wtime();
    printf("Execution time: %.6f seconds\n", end_time - start_time);

    return 0;
}
