/*
 * ImageEdgeDetection_P1.c
 * MPI parallel edge detection – row block distribution.
 * Compile: mpicc -O2 -o ImageEdgeDetection_P1 p1.c -lm
 * Run:     mpirun -np 4 ./ImageEdgeDetection_P1 input.bmp
 *
 * Timing methodology:
 *   Ts        = rank-0 sequential baseline (read + gray + sobel + write)
 *   t_seq     = serial I/O portions of the parallel run (read + write, rank 0)
 *   t_par     = parallel grayscale conversion + Sobel (MPI_MAX across ranks)
 *   t_comm    = Scatterv + halo exchange + Gatherv + Barrier (MPI_MAX)
 *   Tp        = total wall time (MPI_MAX)
 *   Sp        = Ts / Tp
 *   Efficiency= Sp / p
 *   Comm Ratio= t_comm / (t_seq + t_par)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

/* ── BMP structures ─────────────────────────────────────────────────────── */
#pragma pack(push, 1)
typedef struct {
    unsigned short bfType;
    unsigned int   bfSize;
    unsigned short bfReserved1;
    unsigned short bfReserved2;
    unsigned int   bfOffBits;
} BMPFileHeader;

typedef struct {
    unsigned int   biSize;
    int            biWidth;
    int            biHeight;
    unsigned short biPlanes;
    unsigned short biBitCount;
    unsigned int   biCompression;
    unsigned int   biSizeImage;
    int            biXPelsPerMeter;
    int            biYPelsPerMeter;
    unsigned int   biClrUsed;
    unsigned int   biClrImportant;
} BMPInfoHeader;
#pragma pack(pop)

/* ── BMP I/O ────────────────────────────────────────────────────────────── */
static unsigned char *read_bmp(const char *path, int *width, int *height)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    BMPFileHeader fh; BMPInfoHeader ih;
    fread(&fh, sizeof(fh), 1, f);
    fread(&ih, sizeof(ih), 1, f);
    if (fh.bfType != 0x4D42) { fprintf(stderr, "Not a BMP.\n"); fclose(f); return NULL; }
    if (ih.biBitCount != 24)  { fprintf(stderr, "Only 24-bit BMP.\n"); fclose(f); return NULL; }
    if (ih.biCompression != 0){ fprintf(stderr, "Compressed BMP not supported.\n"); fclose(f); return NULL; }
    *width  = ih.biWidth;
    *height = abs(ih.biHeight);
    int flip = ih.biHeight > 0;
    int row_stride = ((*width) * 3 + 3) & ~3;
    unsigned char *pixels = malloc((*width) * (*height) * 3);
    unsigned char *row_buf = malloc(row_stride);
    fseek(f, fh.bfOffBits, SEEK_SET);
    for (int r = 0; r < *height; r++) {
        int dst_row = flip ? (*height - 1 - r) : r;
        fread(row_buf, 1, row_stride, f);
        for (int c = 0; c < *width; c++) {
            pixels[(dst_row * (*width) + c) * 3 + 0] = row_buf[c * 3 + 2];
            pixels[(dst_row * (*width) + c) * 3 + 1] = row_buf[c * 3 + 1];
            pixels[(dst_row * (*width) + c) * 3 + 2] = row_buf[c * 3 + 0];
        }
    }
    free(row_buf); fclose(f);
    return pixels;
}

static int write_bmp_gray(const char *path, const unsigned char *gray, int width, int height)
{
    int row_stride = (width + 3) & ~3;
    BMPFileHeader fh; BMPInfoHeader ih;
    memset(&fh, 0, sizeof(fh)); memset(&ih, 0, sizeof(ih));
    fh.bfType    = 0x4D42;
    fh.bfOffBits = sizeof(fh) + sizeof(ih) + 256 * 4;
    fh.bfSize    = fh.bfOffBits + row_stride * height;
    ih.biSize    = sizeof(ih); ih.biWidth = width; ih.biHeight = height;
    ih.biPlanes  = 1; ih.biBitCount = 8; ih.biSizeImage = row_stride * height;
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    fwrite(&fh, sizeof(fh), 1, f); fwrite(&ih, sizeof(ih), 1, f);
    for (int i = 0; i < 256; i++) {
        unsigned char e[4] = { (unsigned char)i, (unsigned char)i, (unsigned char)i, 0 };
        fwrite(e, 1, 4, f);
    }
    unsigned char *row_buf = calloc(row_stride, 1);
    for (int r = height - 1; r >= 0; r--) {
        memcpy(row_buf, gray + r * width, width);
        fwrite(row_buf, 1, row_stride, f);
    }
    free(row_buf); fclose(f);
    return 0;
}

static void build_output_path(const char *input, const char *suffix, char *out, size_t sz)
{
    const char *dot = strrchr(input, '.');
    if (!dot) dot = input + strlen(input);
    size_t base_len = (size_t)(dot - input);
    if (base_len >= sz) base_len = sz - 1;
    strncpy(out, input, base_len); out[base_len] = '\0';
    strncat(out, suffix, sz - base_len - 1);
}

/* Sequential gray + Sobel on a full image; returns edge image (caller frees). */
static unsigned char *seq_edge(const unsigned char *rgb, int width, int height)
{
    int npix = width * height;
    unsigned char *gray = malloc(npix);
    for (int i = 0; i < npix; i++) {
        double v = 0.299 * rgb[i*3+0] + 0.587 * rgb[i*3+1] + 0.114 * rgb[i*3+2];
        gray[i] = (unsigned char)(v + 0.5);
    }
    int Gx[3][3] = { {-1,0,1},{-2,0,2},{-1,0,1} };
    int Gy[3][3] = { {-1,-2,-1},{0,0,0},{1,2,1} };
    unsigned char *edge = calloc(npix, 1);
    for (int r = 1; r < height - 1; r++)
        for (int c = 1; c < width - 1; c++) {
            int gx = 0, gy = 0;
            for (int dr = -1; dr <= 1; dr++)
                for (int dc = -1; dc <= 1; dc++) {
                    int p = gray[(r+dr)*width+(c+dc)];
                    gx += Gx[dr+1][dc+1] * p;
                    gy += Gy[dr+1][dc+1] * p;
                }
            edge[r*width+c] = (abs(gx)+abs(gy) >= 100) ? 255 : 0;
        }
    free(gray);
    return edge;
}

/* ── Main ───────────────────────────────────────────────────────────────── */
int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);
    double t_total_start = MPI_Wtime();

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 2) {
        if (rank == 0) fprintf(stderr, "Usage: %s <input.bmp>\n", argv[0]);
        MPI_Finalize(); return 1;
    }
    const char *input_path = argv[1];

    int width = 0, height = 0;
    unsigned char *rgb_all = NULL;
    double Ts = 0.0, t_seq_io = 0.0;

    /* ── Rank 0: read image + sequential baseline for Ts ──────────────── */
    if (rank == 0) {
        double ts0 = MPI_Wtime();
        rgb_all = read_bmp(input_path, &width, &height);
        if (!rgb_all) { MPI_Abort(MPI_COMM_WORLD, 1); }

        /* sequential run to measure Ts */
        unsigned char *seq_out = seq_edge(rgb_all, width, height);
        char seq_tmp[1024];
        build_output_path(input_path, "_edge_p1.bmp", seq_tmp, sizeof(seq_tmp));
        write_bmp_gray(seq_tmp, seq_out, width, height);
        free(seq_out);
        Ts = MPI_Wtime() - ts0;
        t_seq_io = Ts; /* the whole sequential baseline is treated as the serial reference */
    }

    MPI_Bcast(&Ts,    1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&width, 1, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(&height,1, MPI_INT,    0, MPI_COMM_WORLD);

    if (nprocs > height) {
        if (rank == 0) fprintf(stderr, "More processes than rows (%d > %d).\n", nprocs, height);
        free(rgb_all); MPI_Finalize(); return 1;
    }

    /* ── Row distribution ─────────────────────────────────────────────── */
    int *sendcounts_rgb = malloc(nprocs * sizeof(int));
    int *displs_rgb     = malloc(nprocs * sizeof(int));
    int *row_counts     = malloc(nprocs * sizeof(int));
    int *row_offsets    = malloc(nprocs * sizeof(int));

    int base = height / nprocs, rem = height % nprocs;
    row_offsets[0] = 0;
    for (int i = 0; i < nprocs; i++) {
        row_counts[i]     = base + (i < rem ? 1 : 0);
        sendcounts_rgb[i] = row_counts[i] * width * 3;
        displs_rgb[i]     = row_offsets[i] * width * 3;
        if (i + 1 < nprocs)
            row_offsets[i+1] = row_offsets[i] + row_counts[i];
    }
    int my_rows   = row_counts[rank];
    int my_offset = row_offsets[rank];

    /* ── Scatter RGB ──────────────────────────────────────────────────── */
    double t_comm0 = MPI_Wtime();
    unsigned char *my_rgb = malloc(my_rows * width * 3);
    MPI_Scatterv(rgb_all, sendcounts_rgb, displs_rgb, MPI_UNSIGNED_CHAR,
                 my_rgb, my_rows * width * 3, MPI_UNSIGNED_CHAR,
                 0, MPI_COMM_WORLD);
    double t_comm_scatter = MPI_Wtime() - t_comm0;
    if (rank == 0) free(rgb_all);

    /* ── Grayscale conversion ─────────────────────────────────────────── */
    double t_par0 = MPI_Wtime();
    unsigned char *my_gray = malloc(my_rows * width);
    for (int i = 0; i < my_rows * width; i++) {
        double v = 0.299*my_rgb[i*3+0] + 0.587*my_rgb[i*3+1] + 0.114*my_rgb[i*3+2];
        my_gray[i] = (unsigned char)(v + 0.5);
    }
    free(my_rgb);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_par_gray = MPI_Wtime() - t_par0;

    /* ── Halo exchange ────────────────────────────────────────────────── */
    double t_halo0 = MPI_Wtime();
    unsigned char *ext = malloc((my_rows + 2) * width);
    memcpy(ext + width, my_gray, my_rows * width);
    int prev = rank - 1, next = rank + 1;
    MPI_Request reqs[4]; int nreqs = 0;
    if (prev >= 0) {
        MPI_Isend(my_gray,                    width, MPI_UNSIGNED_CHAR, prev, 0, MPI_COMM_WORLD, &reqs[nreqs++]);
        MPI_Irecv(ext,                        width, MPI_UNSIGNED_CHAR, prev, 1, MPI_COMM_WORLD, &reqs[nreqs++]);
    } else { memset(ext, 0, width); }
    if (next < nprocs) {
        MPI_Isend(my_gray + (my_rows-1)*width, width, MPI_UNSIGNED_CHAR, next, 1, MPI_COMM_WORLD, &reqs[nreqs++]);
        MPI_Irecv(ext + (my_rows+1)*width,     width, MPI_UNSIGNED_CHAR, next, 0, MPI_COMM_WORLD, &reqs[nreqs++]);
    } else { memset(ext + (my_rows+1)*width, 0, width); }
    MPI_Waitall(nreqs, reqs, MPI_STATUSES_IGNORE);
    free(my_gray);
    double t_halo = MPI_Wtime() - t_halo0;

    /* ── Sobel ────────────────────────────────────────────────────────── */
    double t_sobel0 = MPI_Wtime();
    int Gx[3][3] = { {-1,0,1},{-2,0,2},{-1,0,1} };
    int Gy[3][3] = { {-1,-2,-1},{0,0,0},{1,2,1} };
    const int threshold = 100;
    unsigned char *my_edge = calloc(my_rows * width, 1);

    for (int r = 0; r < my_rows; r++) {
        int global_r = my_offset + r;
        for (int c = 1; c < width - 1; c++) {
            if (global_r == 0 || global_r == height - 1) continue;
            int gx = 0, gy = 0;
            for (int dr = -1; dr <= 1; dr++)
                for (int dc = -1; dc <= 1; dc++) {
                    int p = ext[(r+1+dr)*width + (c+dc)];
                    gx += Gx[dr+1][dc+1] * p;
                    gy += Gy[dr+1][dc+1] * p;
                }
            my_edge[r*width+c] = (abs(gx)+abs(gy) >= threshold) ? 255 : 0;
        }
    }
    free(ext);
    double t_par_sobel = MPI_Wtime() - t_sobel0;
    double t_par_local = t_par_gray + t_par_sobel;

    /* ── Gather ───────────────────────────────────────────────────────── */
    double t_gather0 = MPI_Wtime();
    int *recvcounts = malloc(nprocs * sizeof(int));
    int *rdispls    = malloc(nprocs * sizeof(int));
    for (int i = 0; i < nprocs; i++) {
        recvcounts[i] = row_counts[i] * width;
        rdispls[i]    = row_offsets[i] * width;
    }
    unsigned char *edge_all = NULL;
    if (rank == 0) edge_all = malloc(height * width);
    MPI_Gatherv(my_edge, my_rows * width, MPI_UNSIGNED_CHAR,
                edge_all, recvcounts, rdispls, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);
    free(my_edge);
    double t_gather = MPI_Wtime() - t_gather0;

    /* ── Write output ─────────────────────────────────────────────────── */
    double t_write0 = MPI_Wtime(), t_write = 0;
    char out_path[1024] = "";
    if (rank == 0) {
        build_output_path(input_path, "_edge_p1.bmp", out_path, sizeof(out_path));
        write_bmp_gray(out_path, edge_all, width, height);
        free(edge_all);
        t_write = MPI_Wtime() - t_write0;
    }
    MPI_Bcast(&t_write, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double t_total = MPI_Wtime() - t_total_start;
    double t_comm_local = t_comm_scatter + t_halo + t_gather;
    double t_seq_local  = t_write; /* serial I/O within the parallel run */

    double t_par_max, t_comm_max, t_total_max, t_seq_max;
    MPI_Reduce(&t_par_local,  &t_par_max,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm_local, &t_comm_max,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total,      &t_total_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_seq_local,  &t_seq_max,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double Tp = t_total_max;
        double Sp = Ts / Tp;
        double E  = Sp / nprocs;
        double computation = t_seq_max + t_par_max;
        double comm_ratio  = (computation > 0) ? (t_comm_max / computation) : 0.0;

        printf("Input image              : %s\n", input_path);
        printf("Dimensions               : %d x %d\n", width, height);
        printf("Processes                : %d\n", nprocs);
        printf("Distribution             : Row block\n");
        printf("Threshold                : %d\n", threshold);
        printf("Ts (sequential baseline) : %.6f s\n", Ts);
        printf("Sequential time (I/O)    : %.6f s\n", t_seq_max);
        printf("Parallel time            : %.6f s  (grayscale + Sobel)\n", t_par_max);
        printf("Communication time       : %.6f s  (scatter + halo + gather)\n", t_comm_max);
        printf("Tp (total parallel)      : %.6f s\n", Tp);
        printf("Speedup Sp               : %.4f\n", Sp);
        printf("Comm/Computation ratio   : %.4f\n", comm_ratio);
        printf("Efficiency E             : %.4f\n", E);
        printf("Output image             : %s\n", out_path);
    }

    free(sendcounts_rgb); free(displs_rgb);
    free(row_counts); free(row_offsets);
    free(recvcounts); free(rdispls);
    MPI_Finalize();
    return 0;
}
