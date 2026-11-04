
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

    /* local_A: R rows of A (R×N).  sendbuf/recvbuf: P blocks of R×R.
     * local_B: R rows of B (R×N) — row-major, unlike Programs 2-4. */
    int *local_A = malloc(R * N * sizeof(int));
    int *sendbuf = malloc(R * N * sizeof(int));
    int *recvbuf = malloc(R * N * sizeof(int));
    int *local_B = malloc(R * N * sizeof(int));
    if (!local_A || !sendbuf || !recvbuf || !local_B) { MPI_Abort(MPI_COMM_WORLD, 1); }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_wall = MPI_Wtime();

    /* Distribute R rows to each process via MPI_Send/Recv */
    double t_comm = 0.0;
    double tc0 = MPI_Wtime();

    if (rank == 0) {
        for (int i = 0; i < R * N; i++)
            local_A[i] = A[i];
        for (int q = 1; q < P; q++)
            MPI_Send(&A[q * R * N], R * N, MPI_INT, q, 0, MPI_COMM_WORLD);
    } else {
        MPI_Recv(local_A, R * N, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    t_comm += MPI_Wtime() - tc0;

    /* Pack sendbuf: for each destination q, extract columns [q*R .. (q+1)*R-1] */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_comp = MPI_Wtime();

    /* sendbuf[q*R*R + r*R + c] = local_A[r*N + q*R + c] */
    for (int q = 0; q < P; q++)
        for (int r = 0; r < R; r++)
            for (int c = 0; c < R; c++)
                sendbuf[q * R * R + r * R + c] = local_A[r * N + q * R + c];

    double t_pack = MPI_Wtime() - t_comp;

    /* MPI_Alltoall: exchange R*R elements between every pair of processes */
    double tc2 = MPI_Wtime();

    /* After Alltoall: recvbuf[s*R*R + r*R + c] = A[s*R+r][rank*R+c] */
    MPI_Alltoall(sendbuf, R * R, MPI_INT,
                 recvbuf, R * R, MPI_INT,
                 MPI_COMM_WORLD);

    t_comm += MPI_Wtime() - tc2;

    /* Unpack recvbuf into local_B (R rows of B) */
    double t_unpack = MPI_Wtime();

    /* local_B[r2*N + s*R + r1] = recvbuf[s*R*R + r1*R + r2]
     * => B[rank*R+r2][s*R+r1] = A[s*R+r1][rank*R+r2]  (correct transpose) */
    for (int s = 0; s < P; s++)
        for (int r1 = 0; r1 < R; r1++)
            for (int r2 = 0; r2 < R; r2++)
                local_B[r2 * N + s * R + r1] = recvbuf[s * R * R + r1 * R + r2];

    double t_comp_local = t_pack + (MPI_Wtime() - t_unpack);
    double parallel_time = 0.0;
    MPI_Reduce(&t_comp_local, &parallel_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* Collect local_B at rank 0 via MPI_Send/Recv */
    double tc3 = MPI_Wtime();

    if (rank == 0) {
        /* local_B for rank q is exactly B rows [q*R .. (q+1)*R-1] */
        for (int i = 0; i < R * N; i++)
            B[i] = local_B[i];

        int *tmp = malloc(R * N * sizeof(int));
        for (int q = 1; q < P; q++) {
            MPI_Recv(tmp, R * N, MPI_INT, q, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (int i = 0; i < R * N; i++)
                B[q * R * N + i] = tmp[i];
        }
        free(tmp);
    } else {
        MPI_Send(local_B, R * N, MPI_INT, 0, 1, MPI_COMM_WORLD);
    }

    t_comm += MPI_Wtime() - tc3;

    MPI_Barrier(MPI_COMM_WORLD);
    double tp = MPI_Wtime() - t_wall;

    double comm_max = 0.0;
    MPI_Reduce(&t_comm, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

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
                fprintf(csv, "MatrixTranspose_MPI_Alltoall_SendRecv,%d,%d,%.9f,%.9f,%.9f,%.4f,"
                        "%.4f,%.4f,%.9f,%.9f,%.9f,%.4f\n",
                        N, P, ts, tp, tp, ts/tp, Sp, E,
                        sequential_time, parallel_time, comm_max, ratio);
            else
                fprintf(csv, "MatrixTranspose_MPI_Alltoall_SendRecv,%d,%d,%.9f,,%.9f,,%.4f,%.4f,"
                        "%.9f,%.9f,%.9f,%.4f\n",
                        N, P, ts, tp, Sp, E,
                        sequential_time, parallel_time, comm_max, ratio);
            fclose(csv);
        }
    }

    free(local_A); free(sendbuf); free(recvbuf); free(local_B);
    if (rank == 0) { free(A); free(B); }
    MPI_Finalize();
    return 0;
}
