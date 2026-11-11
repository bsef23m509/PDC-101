/*
 * ImageEdgeDetection_P3.c
 * MPI parallel edge detection – 2D block-cyclic distribution.
 * Compile: mpicc -O2 -o ImageEdgeDetection_P3 p3.c -lm
 * Run:     mpirun -np 4 ./ImageEdgeDetection_P3 input.bmp
 *
 * Process grid: grid_rows x grid_cols (closest to square).
 * Block size: BLOCK_R x BLOCK_C pixels.
 * Block at image-block position (br, bc) goes to process
 *   (br % grid_rows, bc % grid_cols).
 * Halo: rank 0 gathers all gray pixels and broadcasts the full
 *   gray image so every process can apply the 3x3 Sobel mask
 *   without custom per-block point-to-point exchanges.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>

#define BLOCK_R 32
#define BLOCK_C 32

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

static unsigned char *read_bmp(const char *path, int *width, int *height)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    BMPFileHeader fh; BMPInfoHeader ih;
    fread(&fh, sizeof(fh), 1, f); fread(&ih, sizeof(ih), 1, f);
    if (fh.bfType != 0x4D42) { fprintf(stderr, "Not a BMP.\n"); fclose(f); return NULL; }
    if (ih.biBitCount != 24)  { fprintf(stderr, "Only 24-bit BMP.\n"); fclose(f); return NULL; }
    if (ih.biCompression != 0){ fprintf(stderr, "Compressed BMP not supported.\n"); fclose(f); return NULL; }
    *width = ih.biWidth; *height = abs(ih.biHeight);
    int flip = ih.biHeight > 0;
    int row_stride = ((*width) * 3 + 3) & ~3;
    unsigned char *pixels = malloc((*width) * (*height) * 3);
    unsigned char *row_buf = malloc(row_stride);
    fseek(f, fh.bfOffBits, SEEK_SET);
    for (int r = 0; r < *height; r++) {
        int dst = flip ? (*height - 1 - r) : r;
        fread(row_buf, 1, row_stride, f);
        for (int c = 0; c < *width; c++) {
            pixels[(dst * (*width) + c)*3+0] = row_buf[c*3+2];
            pixels[(dst * (*width) + c)*3+1] = row_buf[c*3+1];
            pixels[(dst * (*width) + c)*3+2] = row_buf[c*3+0];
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
    fh.bfOffBits = sizeof(fh) + sizeof(ih) + 256*4;
    fh.bfSize    = fh.bfOffBits + row_stride * height;
    ih.biSize = sizeof(ih); ih.biWidth = width; ih.biHeight = height;
    ih.biPlanes = 1; ih.biBitCount = 8; ih.biSizeImage = row_stride * height;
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

static unsigned char *seq_edge(const unsigned char *rgb, int width, int height)
{
    int npix = width * height;
    unsigned char *gray = malloc(npix);
    for (int i = 0; i < npix; i++) {
        double v = 0.299*rgb[i*3+0] + 0.587*rgb[i*3+1] + 0.114*rgb[i*3+2];
        gray[i] = (unsigned char)(v + 0.5);
    }
    int Gx[3][3] = { {-1,0,1},{-2,0,2},{-1,0,1} };
    int Gy[3][3] = { {-1,-2,-1},{0,0,0},{1,2,1} };
    unsigned char *edge = calloc(npix, 1);
    for (int r = 1; r < height-1; r++)
        for (int c = 1; c < width-1; c++) {
            int gx = 0, gy = 0;
            for (int dr = -1; dr <= 1; dr++)
                for (int dc = -1; dc <= 1; dc++) {
                    int p = gray[(r+dr)*width+(c+dc)];
                    gx += Gx[dr+1][dc+1]*p; gy += Gy[dr+1][dc+1]*p;
                }
            edge[r*width+c] = (abs(gx)+abs(gy) >= 100) ? 255 : 0;
        }
    free(gray);
    return edge;
}

/* Compute a near-square 2D grid for nprocs processes. */
static void compute_grid(int nprocs, int *gr, int *gc)
{
    *gr = (int)sqrt((double)nprocs);
    while (*gr > 1 && nprocs % *gr != 0) (*gr)--;
    *gc = nprocs / *gr;
}

/*
 * A single 2D block owned by a process: top-left corner (r0,c0) and size rn x cn.
 */
typedef struct { int r0, c0, rn, cn; } Block;

/*
 * Build the list of blocks owned by process (pr, pc) in a grid_r x grid_c grid
 * over an image of size img_h x img_w with block size BLOCK_R x BLOCK_C.
 */
static Block *build_block_list(int pr, int pc, int grid_r, int grid_c,
                                int img_h, int img_w, int *nblocks_out)
{
    int nbr = (img_h + BLOCK_R - 1) / BLOCK_R;
    int nbc = (img_w + BLOCK_C - 1) / BLOCK_C;
    int max_b = ((nbr + grid_r - 1) / grid_r + 1) * ((nbc + grid_c - 1) / grid_c + 1) + 1;
    Block *list = malloc(max_b * sizeof(Block));
    int n = 0;
    for (int br = pr; br < nbr; br += grid_r) {
        int r0 = br * BLOCK_R;
        int rn = (r0 + BLOCK_R <= img_h) ? BLOCK_R : (img_h - r0);
        for (int bc = pc; bc < nbc; bc += grid_c) {
            int c0 = bc * BLOCK_C;
            int cn = (c0 + BLOCK_C <= img_w) ? BLOCK_C : (img_w - c0);
            list[n].r0 = r0; list[n].c0 = c0;
            list[n].rn = rn; list[n].cn = cn;
            n++;
        }
    }
    *nblocks_out = n;
    return list;
}

/* Total pixel count across a block list. */
static int block_list_npix(const Block *bl, int nb)
{
    int n = 0;
    for (int i = 0; i < nb; i++) n += bl[i].rn * bl[i].cn;
    return n;
}

/* Pack RGB pixels for all blocks in a list into a contiguous buffer. */
static void pack_blocks_rgb(const unsigned char *src, int width,
                             const Block *bl, int nb, unsigned char *dst)
{
    int off = 0;
    for (int i = 0; i < nb; i++)
        for (int r = bl[i].r0; r < bl[i].r0 + bl[i].rn; r++) {
            memcpy(dst + off, src + (r * width + bl[i].c0)*3, bl[i].cn*3);
            off += bl[i].cn * 3;
        }
}

/* Unpack gray pixels from a contiguous buffer back into the full image. */
static void unpack_blocks(const unsigned char *src, int width,
                           const Block *bl, int nb, unsigned char *dst)
{
    int off = 0;
    for (int i = 0; i < nb; i++)
        for (int r = bl[i].r0; r < bl[i].r0 + bl[i].rn; r++) {
            memcpy(dst + r * width + bl[i].c0, src + off, bl[i].cn);
            off += bl[i].cn;
        }
}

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
    double Ts = 0.0;

    /* 1. Rank 0: read image + sequential baseline for Ts */
    if (rank == 0) {
        double ts0 = MPI_Wtime();
        rgb_all = read_bmp(input_path, &width, &height);
        if (!rgb_all) { MPI_Abort(MPI_COMM_WORLD, 1); }
        unsigned char *seq_out = seq_edge(rgb_all, width, height);
        char tmp[1024];
        build_output_path(input_path, "_edge_p3.bmp", tmp, sizeof(tmp));
        write_bmp_gray(tmp, seq_out, width, height);
        free(seq_out);
        Ts = MPI_Wtime() - ts0;
    }

    MPI_Bcast(&Ts,     1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(&width,  1, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT,    0, MPI_COMM_WORLD);

    /* 2. 2D process grid and block list for this process */
    int grid_r, grid_c;
    compute_grid(nprocs, &grid_r, &grid_c);
    int pr = rank / grid_c;
    int pc = rank % grid_c;

    int my_nb;
    Block *my_blocks = build_block_list(pr, pc, grid_r, grid_c,
                                        height, width, &my_nb);
    int my_npix = block_list_npix(my_blocks, my_nb);

    /* 3. Rank 0 packs and scatters RGB blocks to each process */
    double t_comm0 = MPI_Wtime();
    int *sendcounts = calloc(nprocs, sizeof(int));
    int *sdispls    = calloc(nprocs, sizeof(int));
    unsigned char *send_buf = NULL;

    if (rank == 0) {
        int off = 0;
        for (int dst = 0; dst < nprocs; dst++) {
            int dst_pr = dst / grid_c, dst_pc = dst % grid_c;
            int dst_nb;
            Block *dst_bl = build_block_list(dst_pr, dst_pc, grid_r, grid_c,
                                              height, width, &dst_nb);
            sendcounts[dst] = block_list_npix(dst_bl, dst_nb) * 3;
            sdispls[dst]    = off;
            off            += sendcounts[dst];
            free(dst_bl);
        }
        send_buf = malloc(off);
        for (int dst = 0; dst < nprocs; dst++) {
            int dst_pr = dst / grid_c, dst_pc = dst % grid_c;
            int dst_nb;
            Block *dst_bl = build_block_list(dst_pr, dst_pc, grid_r, grid_c,
                                              height, width, &dst_nb);
            pack_blocks_rgb(rgb_all, width, dst_bl, dst_nb,
                            send_buf + sdispls[dst]);
            free(dst_bl);
        }
        free(rgb_all);
    }

    unsigned char *my_rgb = malloc(my_npix * 3);
    MPI_Scatterv(send_buf, sendcounts, sdispls, MPI_UNSIGNED_CHAR,
                 my_rgb, my_npix * 3, MPI_UNSIGNED_CHAR,
                 0, MPI_COMM_WORLD);
    if (rank == 0) free(send_buf);
    free(sendcounts); free(sdispls);
    double t_comm_scatter = MPI_Wtime() - t_comm0;

    /* 4. Grayscale conversion */
    double t_par0 = MPI_Wtime();
    unsigned char *my_gray = malloc(my_npix);
    for (int i = 0; i < my_npix; i++) {
        double v = 0.299*my_rgb[i*3+0] + 0.587*my_rgb[i*3+1] + 0.114*my_rgb[i*3+2];
        my_gray[i] = (unsigned char)(v + 0.5);
    }
    free(my_rgb);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_par_gray = MPI_Wtime() - t_par0;

    /*
     * 5. Halo exchange for 2D block-cyclic:
     * Gather all gray pixels at rank 0, then broadcast the complete
     * gray image so every process has the full context for Sobel.
     */
    double t_halo0 = MPI_Wtime();

    int *recvcounts_g = calloc(nprocs, sizeof(int));
    int *rdispls_g    = calloc(nprocs, sizeof(int));
    if (rank == 0) {
        int off = 0;
        for (int src = 0; src < nprocs; src++) {
            int src_pr = src / grid_c, src_pc = src % grid_c;
            int src_nb;
            Block *src_bl = build_block_list(src_pr, src_pc, grid_r, grid_c,
                                              height, width, &src_nb);
            recvcounts_g[src] = block_list_npix(src_bl, src_nb);
            rdispls_g[src]    = off;
            off              += recvcounts_g[src];
            free(src_bl);
        }
    }
    MPI_Bcast(recvcounts_g, nprocs, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(rdispls_g,    nprocs, MPI_INT, 0, MPI_COMM_WORLD);

    unsigned char *recv_gray = NULL;
    if (rank == 0) recv_gray = malloc(height * width);
    MPI_Gatherv(my_gray, my_npix, MPI_UNSIGNED_CHAR,
                recv_gray, recvcounts_g, rdispls_g, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);
    free(my_gray);
    free(recvcounts_g); free(rdispls_g);

    /* Rank 0 unpacks the gathered gray into the full image, then broadcasts */
    unsigned char *gray_all = malloc(height * width);
    if (rank == 0) {
        for (int src = 0; src < nprocs; src++) {
            int src_pr = src / grid_c, src_pc = src % grid_c;
            int src_nb;
            Block *src_bl = build_block_list(src_pr, src_pc, grid_r, grid_c,
                                              height, width, &src_nb);
            int packed_off = 0;
            for (int j = 0; j < src; j++) {
                int pj_pr = j / grid_c, pj_pc = j % grid_c;
                int pj_nb;
                Block *pj_bl = build_block_list(pj_pr, pj_pc, grid_r, grid_c,
                                                height, width, &pj_nb);
                packed_off += block_list_npix(pj_bl, pj_nb);
                free(pj_bl);
            }
            unpack_blocks(recv_gray + packed_off, width, src_bl, src_nb, gray_all);
            free(src_bl);
        }
        free(recv_gray);
    }
    MPI_Bcast(gray_all, height * width, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    double t_halo = MPI_Wtime() - t_halo0;

    /* 6. Sobel edge detection on this process's blocks using the full gray image */
    double t_sobel0 = MPI_Wtime();
    int Gx[3][3] = { {-1,0,1},{-2,0,2},{-1,0,1} };
    int Gy[3][3] = { {-1,-2,-1},{0,0,0},{1,2,1} };
    const int threshold = 100;
    unsigned char *my_edge = calloc(my_npix, 1);

    int pixel_idx = 0;
    for (int i = 0; i < my_nb; i++) {
        for (int r = my_blocks[i].r0; r < my_blocks[i].r0 + my_blocks[i].rn; r++) {
            for (int c = my_blocks[i].c0; c < my_blocks[i].c0 + my_blocks[i].cn; c++) {
                if (r == 0 || r == height-1 || c == 0 || c == width-1) {
                    my_edge[pixel_idx++] = 0;
                    continue;
                }
                int gx = 0, gy = 0;
                for (int dr = -1; dr <= 1; dr++)
                    for (int dc = -1; dc <= 1; dc++) {
                        int p = gray_all[(r+dr)*width + (c+dc)];
                        gx += Gx[dr+1][dc+1]*p; gy += Gy[dr+1][dc+1]*p;
                    }
                my_edge[pixel_idx++] = (abs(gx)+abs(gy) >= threshold) ? 255 : 0;
            }
        }
    }
    free(gray_all);
    double t_par_sobel = MPI_Wtime() - t_sobel0;
    double t_par_local = t_par_gray + t_par_sobel;

    /* 7. Gather edge blocks at rank 0 */
    double t_gather0 = MPI_Wtime();
    int *recvcounts_e = calloc(nprocs, sizeof(int));
    int *rdispls_e    = calloc(nprocs, sizeof(int));
    if (rank == 0) {
        int off = 0;
        for (int src = 0; src < nprocs; src++) {
            int src_pr = src / grid_c, src_pc = src % grid_c;
            int src_nb;
            Block *src_bl = build_block_list(src_pr, src_pc, grid_r, grid_c,
                                              height, width, &src_nb);
            recvcounts_e[src] = block_list_npix(src_bl, src_nb);
            rdispls_e[src]    = off;
            off              += recvcounts_e[src];
            free(src_bl);
        }
    }
    MPI_Bcast(recvcounts_e, nprocs, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(rdispls_e,    nprocs, MPI_INT, 0, MPI_COMM_WORLD);

    unsigned char *recv_edge = NULL;
    if (rank == 0) recv_edge = malloc(height * width);
    MPI_Gatherv(my_edge, my_npix, MPI_UNSIGNED_CHAR,
                recv_edge, recvcounts_e, rdispls_e, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);
    free(my_edge); free(my_blocks);
    free(recvcounts_e); free(rdispls_e);
    double t_gather = MPI_Wtime() - t_gather0;

    /* 8. Rank 0: unpack and write output */
    double t_write0 = MPI_Wtime(), t_write = 0;
    char out_path[1024] = "";
    if (rank == 0) {
        unsigned char *edge_all = calloc(height * width, 1);
        for (int src = 0; src < nprocs; src++) {
            int src_pr = src / grid_c, src_pc = src % grid_c;
            int src_nb;
            Block *src_bl = build_block_list(src_pr, src_pc, grid_r, grid_c,
                                              height, width, &src_nb);
            int packed_off = 0;
            for (int j = 0; j < src; j++) {
                int pj_pr = j / grid_c, pj_pc = j % grid_c;
                int pj_nb;
                Block *pj_bl = build_block_list(pj_pr, pj_pc, grid_r, grid_c,
                                                height, width, &pj_nb);
                packed_off += block_list_npix(pj_bl, pj_nb);
                free(pj_bl);
            }
            unpack_blocks(recv_edge + packed_off, width, src_bl, src_nb, edge_all);
            free(src_bl);
        }
        free(recv_edge);
        build_output_path(input_path, "_edge_p3.bmp", out_path, sizeof(out_path));
        write_bmp_gray(out_path, edge_all, width, height);
        free(edge_all);
        t_write = MPI_Wtime() - t_write0;
    }
    MPI_Bcast(&t_write, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* 9. Reduce timing and print */
    double t_total      = MPI_Wtime() - t_total_start;
    double t_comm_local = t_comm_scatter + t_halo + t_gather;
    double t_seq_local  = t_write;

    double t_par_max, t_comm_max, t_total_max, t_seq_max;
    MPI_Reduce(&t_par_local,  &t_par_max,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_comm_local, &t_comm_max,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total,      &t_total_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_seq_local,  &t_seq_max,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double Tp          = t_total_max;
        double Sp          = Ts / Tp;
        double E           = Sp / nprocs;
        double computation = t_seq_max + t_par_max;
        double comm_ratio  = (computation > 0) ? (t_comm_max / computation) : 0.0;

        printf("Input image              : %s\n", input_path);
        printf("Dimensions               : %d x %d\n", width, height);
        printf("Processes                : %d\n", nprocs);
        printf("Process grid             : %d x %d\n", grid_r, grid_c);
        printf("Block size               : %d x %d\n", BLOCK_R, BLOCK_C);
        printf("Distribution             : 2D block-cyclic\n");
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

    MPI_Finalize();
    return 0;
}
