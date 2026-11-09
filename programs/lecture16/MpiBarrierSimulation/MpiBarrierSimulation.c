#include <mpi.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Each process sleeps for a different amount to simulate varying computation
    int sleep_time = rank + 1;

    double start = MPI_Wtime();

    printf("Process %d: starting computation (will take %d second(s))\n",
           rank, sleep_time);
    fflush(stdout);

    sleep(sleep_time);

    double after_compute = MPI_Wtime();
    double compute_time = after_compute - start;

    printf("Process %d: computation done in %.3f s, now waiting at barrier\n",
           rank, compute_time);
    fflush(stdout);

    MPI_Barrier(MPI_COMM_WORLD);

    double after_barrier = MPI_Wtime();
    double wait_time = after_barrier - after_compute;
    double total_time = after_barrier - start;

    printf("Process %d: passed barrier | compute=%.3f s | wait=%.3f s | total=%.3f s\n",
           rank, compute_time, wait_time, total_time);
    fflush(stdout);

    MPI_Finalize();
    return 0;
}
