
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

static void print_matrix(const int *M, int N, const char *label)
{
    printf("%s (%dx%d):\n", label, N, N);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) printf("%4d", M[i * N + j]);
        printf("\n");
    }
    printf("\n");
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc < 2) {
        if (rank == 0) printf("Usage: mpirun -np P %s <N>\n", argv[0]);
        MPI_Finalize(); return 1;
    }

    int N = atoi(argv[1]);
    if (N <= 0 || N % P != 0) {
        if (rank == 0)
            printf("Error: N=%d must be positive and divisible by P=%d.\n", N, P);
        MPI_Finalize(); return 1;
    }

    int R = N / P;   /* rows per process */

    /* Sequential init at rank 0 */
    int *A = NULL, *B = NULL;
    double ts = 0.0, sequential_time = 0.0;

    if (rank == 0) {
        A = malloc(N * N * sizeof(int));
        B = calloc(N * N, sizeof(int));
        if (!A || !B) { MPI_Abort(MPI_COMM_WORLD, 1); }

        /* Measure sequential init time */
        double t_seq = MPI_Wtime();
        for (int i = 0; i < N * N; i++) A[i] = i + 1;
        sequential_time = MPI_Wtime() - t_seq;

        int *Btmp = malloc(N * N * sizeof(int));
        double t_ts = MPI_Wtime();
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                Btmp[j * N + i] = A[i * N + j];
        ts = MPI_Wtime() - t_ts;
        free(Btmp);
    }

    int *local_A = malloc(R * N * sizeof(int));
    int *local_B = malloc(N * R * sizeof(int));
    if (!local_A || !local_B) { MPI_Abort(MPI_COMM_WORLD, 1); }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_wall = MPI_Wtime();

    /* Phase 1: Distribute R rows to each process (communication) */
    double t_comm = 0.0;
    double tc0 = MPI_Wtime();

    if (rank == 0) {
        /* Rank 0 keeps its own first R rows */
        for (int i = 0; i < R * N; i++)
            local_A[i] = A[i];
        /* Send rows q*R .. (q+1)*R-1 to process q */
        for (int q = 1; q < P; q++)
            MPI_Send(&A[q * R * N], R * N, MPI_INT, q, 0, MPI_COMM_WORLD);
    } else {
        MPI_Recv(local_A, R * N, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    t_comm += MPI_Wtime() - tc0;

    /* Local transpose (parallel computation) */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comp = MPI_Wtime();

    for (int r = 0; r < R; r++)
        for (int c = 0; c < N; c++)
            local_B[c * R + r] = local_A[r * N + c];

    double t_comp_local = MPI_Wtime() - t_comp;
    double parallel_time = 0.0;
    MPI_Reduce(&t_comp_local, &parallel_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* Collect contributions at rank 0 (communication) */
    double tc1 = MPI_Wtime();

    if (rank == 0) {
        /* Place rank 0's contribution into B */
        for (int c = 0; c < N; c++)
            for (int r = 0; r < R; r++)
                B[c * N + r] = local_B[c * R + r];

        int *tmp = malloc(N * R * sizeof(int));
        for (int q = 1; q < P; q++) {
            MPI_Recv(tmp, N * R, MPI_INT, q, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            /* Place: B[c][q*R+r] = tmp[c*R+r] */
            for (int c = 0; c < N; c++)
                for (int r = 0; r < R; r++)
                    B[c * N + q * R + r] = tmp[c * R + r];
        }
        free(tmp);
    } else {
        MPI_Send(local_B, N * R, MPI_INT, 0, 1, MPI_COMM_WORLD);
    }

    t_comm += MPI_Wtime() - tc1;

    MPI_Barrier(MPI_COMM_WORLD);
    double tp = MPI_Wtime() - t_wall;

    /* Reduce communication time to max across processes */
    double comm_max = 0.0;
    MPI_Reduce(&t_comm, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* Output at rank 0 */
    if (rank == 0) {
        if (N <= 16) {
            print_matrix(A, N, "Original matrix");
            print_matrix(B, N, "Transposed matrix");
        }

        double Sp        = ts / tp;
        double E         = Sp / P;
        double denom     = sequential_time + parallel_time;
        double ratio     = (denom > 0.0) ? comm_max / denom : 0.0;
        double phase_sum = sequential_time + parallel_time + comm_max;

        printf("Matrix Size: %dx%d\n", N, N);
        printf("Number of Processes: %d\n\n", P);
        printf("Sequential Baseline Time (ts):      %.9f s\n", ts);
        printf("Parallel Total Execution Time (tp): %.9f s\n\n", tp);
        printf("Sequential Component Time:          %.9f s\n", sequential_time);
        printf("Parallel Computation Time:          %.9f s\n", parallel_time);
        printf("Communication Time:                 %.9f s\n", comm_max);
        printf("Sum of Phase Times:                 %.9f s\n\n", phase_sum);
        printf("Speedup (Sp = ts/tp):               %.4f\n", Sp);
        printf("Efficiency (E = Sp/P):              %.4f (%.2f%%)\n", E, E * 100.0);
        printf("Comm/Comp Ratio:                    %.4f\n\n", ratio);

        if (P == 1)
            printf("Parallel Execution with 1 Process (t1 = tp): %.9f s\n"
                   "ts/t1: %.4f\n\n", tp, ts / tp);

        FILE *csv = fopen("../results.csv", "a");
        if (csv) {
            if (P == 1)
                fprintf(csv, "MatrixTranspose_MPI_SendRecv,%d,%d,%.9f,%.9f,%.9f,%.4f,"
                        "%.4f,%.4f,%.9f,%.9f,%.9f,%.4f\n",
                        N, P, ts, tp, tp, ts/tp, Sp, E,
                        sequential_time, parallel_time, comm_max, ratio);
            else
                fprintf(csv, "MatrixTranspose_MPI_SendRecv,%d,%d,%.9f,,%.9f,,%.4f,%.4f,"
                        "%.9f,%.9f,%.9f,%.4f\n",
                        N, P, ts, tp, Sp, E,
                        sequential_time, parallel_time, comm_max, ratio);
            fclose(csv);
        }
    }

    free(local_A); free(local_B);
    if (rank == 0) { free(A); free(B); }
    MPI_Finalize();
    return 0;
}
