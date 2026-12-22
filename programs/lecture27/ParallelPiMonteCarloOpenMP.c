#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

int main(int argc, char *argv[]) {
    long long n = argc > 1 ? atoll(argv[1]) : 10000000;

    if (n <= 0)
        return 1;

    double totalTime = 0;
    long long m = 0;

        double start = omp_get_wtime();

        #pragma omp parallel reduction(+:m)
        {
            unsigned int seed = 42u + 1009u * omp_get_thread_num();

            #pragma omp for schedule(static)
            for (long long i = 0; i < n; i++) {
                double x = rand_r(&seed) / (double)RAND_MAX;
                double y = rand_r(&seed) / (double)RAND_MAX;

                if (x*x + y*y <= 1.0)
                    m++;
            }
        }

        totalTime = omp_get_wtime() - start;

    double estimatedPi = 4.0 * m / n;

    printf("N = %lld\n", n);
    printf("Points inside = %lld\n", m);
    printf("Estimated Pi = %.10f\n", estimatedPi);
    printf("Time = %.9f seconds\n", totalTime);

    return 0;
}