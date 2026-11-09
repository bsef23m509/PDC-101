#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // ---- Setup (rank 0 defines problem, broadcasts) ----
    int n = 12, w = 4;
    double *global_arr = NULL;

    if (rank == 0) {
        if (n % size != 0) {
            fprintf(stderr, "Error: n=%d must be divisible by p=%d\n", n, size);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        global_arr = malloc(n * sizeof(double));
        for (int i = 0; i < n; i++) global_arr[i] = i + 1.0;

        printf("n=%d  w=%d  p=%d\nInput: ", n, w, size);
        for (int i = 0; i < n; i++) printf("%.0f ", global_arr[i]);
        printf("\n");
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&w, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // ---- Block distribution ----
    int bs = n / size;   // block size per process

    double *local = malloc(bs * sizeof(double));
    MPI_Scatter(global_arr, bs, MPI_DOUBLE,
                local,      bs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ---- Determine halo: w-1 elements right after my block ----
    // Last process needs no halo (no windows extend beyond the array).
    // Other processes need min(w-1, elements remaining after my block).
    int halo_needed = 0;
    if (rank < size - 1) {
        int start_after_me = (rank + 1) * bs;
        halo_needed = imin(w - 1, n - start_after_me);
    }

    double *halo = (halo_needed > 0) ? malloc(halo_needed * sizeof(double)) : NULL;

    // ---- Count sends and receives (to size request arrays) ----

    // Receives: I receive from rank+1, rank+2, ... filling halo left to right.
    // Process src=rank+k contributes local[0..cnt-1] into halo[(k-1)*bs .. (k-1)*bs+cnt-1].
    int nrecv = 0;
    {
        int filled = 0;
        for (int src = rank + 1; src < size && filled < halo_needed; src++) {
            int cnt = imin(halo_needed - filled, bs);
            if (cnt > 0) nrecv++;
            filled += cnt;
        }
    }

    // Sends: I send to dst = rank-1, rank-2, ... if they need data from me.
    // Process dst=rank-k needs my data at offset (k-1)*bs in its halo.
    // Its halo size is min(w-1, n-(dst+1)*bs).  I contribute when (k-1)*bs < dst_halo.
    int nsend = 0;
    for (int dst = rank - 1; dst >= 0; dst--) {
        int dst_halo = imin(w - 1, n - (dst + 1) * bs);
        int off      = (rank - dst - 1) * bs;    // offset into dst's halo
        if (off >= dst_halo) break;               // dst doesn't need data this far out
        int cnt = imin(dst_halo - off, bs);
        if (cnt > 0) nsend++;
    }

    MPI_Request *recv_reqs = malloc(imax(nrecv, 1) * sizeof(MPI_Request));
    MPI_Request *send_reqs = malloc(imax(nsend, 1) * sizeof(MPI_Request));

    // ---- Post all receives, then all sends ----

    {
        int r = 0, filled = 0;
        for (int src = rank + 1; src < size && filled < halo_needed; src++) {
            int cnt = imin(halo_needed - filled, bs);
            if (cnt > 0)
                MPI_Irecv(&halo[filled], cnt, MPI_DOUBLE, src, 0,
                          MPI_COMM_WORLD, &recv_reqs[r++]);
            filled += cnt;
        }
    }

    {
        int s = 0;
        for (int dst = rank - 1; dst >= 0; dst--) {
            int dst_halo = imin(w - 1, n - (dst + 1) * bs);
            int off      = (rank - dst - 1) * bs;
            if (off >= dst_halo) break;
            int cnt = imin(dst_halo - off, bs);
            if (cnt > 0)
                MPI_Isend(local, cnt, MPI_DOUBLE, dst, 0,
                          MPI_COMM_WORLD, &send_reqs[s++]);
        }
    }

    MPI_Waitall(nrecv, recv_reqs, MPI_STATUSES_IGNORE);
    MPI_Waitall(nsend, send_reqs, MPI_STATUSES_IGNORE);

    // ---- Compute moving averages using local data + halo ----
    // Extended view: local[0..bs-1] || halo[0..halo_needed-1]
    // Window starting at local index i uses indices i..i+w-1 in extended view.
    // Number of complete windows: (bs + halo_needed) - w + 1
    int ext_size = bs + halo_needed;
    int num_avgs = imax(ext_size - w + 1, 0);

    // Output array aligned with block (index i = window starting at local position i)
    double *local_out = calloc(bs, sizeof(double));

    for (int i = 0; i < num_avgs; i++) {
        double sum = 0.0;
        for (int k = 0; k < w; k++) {
            int idx = i + k;
            sum += (idx < bs) ? local[idx] : halo[idx - bs];
        }
        local_out[i] = sum / w;
    }

    // ---- Gather output at root and print ----
    double *global_out = (rank == 0) ? malloc(n * sizeof(double)) : NULL;
    MPI_Gather(local_out, bs, MPI_DOUBLE,
               global_out, bs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int total = n - w + 1;
        printf("Moving averages (w=%d, %d total):\n", w, total);
        for (int i = 0; i < total; i++)
            printf("  out[%2d] = %.4f\n", i, global_out[i]);
        free(global_arr);
        free(global_out);
    }

    free(local);
    free(local_out);
    if (halo) free(halo);
    free(recv_reqs);
    free(send_reqs);

    MPI_Finalize();
    return 0;
}
