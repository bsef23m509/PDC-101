#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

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

    BMPFileHeader fh;
    BMPInfoHeader ih;
    fread(&fh, sizeof(fh), 1, f);
    fread(&ih, sizeof(ih), 1, f);

    if (fh.bfType != 0x4D42) { fprintf(stderr, "Not a BMP file.\n"); fclose(f); return NULL; }
    if (ih.biBitCount != 24)  { fprintf(stderr, "Only 24-bit BMP supported.\n"); fclose(f); return NULL; }
    if (ih.biCompression != 0){ fprintf(stderr, "Compressed BMP not supported.\n"); fclose(f); return NULL; }

    *width  = ih.biWidth;
    *height = abs(ih.biHeight);
    int flip = ih.biHeight > 0; /* BMP stores rows bottom-up when positive */

    int row_stride = ((*width) * 3 + 3) & ~3; /* padded to 4 bytes */
    unsigned char *pixels = malloc((*width) * (*height) * 3);
    unsigned char *row_buf = malloc(row_stride);
    if (!pixels || !row_buf) { fprintf(stderr, "malloc failed.\n"); fclose(f); return NULL; }

    fseek(f, fh.bfOffBits, SEEK_SET);
    for (int r = 0; r < *height; r++) {
        int dst_row = flip ? (*height - 1 - r) : r;
        fread(row_buf, 1, row_stride, f);
        /* BMP stores BGR, convert to RGB */
        for (int c = 0; c < *width; c++) {
            pixels[(dst_row * (*width) + c) * 3 + 0] = row_buf[c * 3 + 2]; /* R */
            pixels[(dst_row * (*width) + c) * 3 + 1] = row_buf[c * 3 + 1]; /* G */
            pixels[(dst_row * (*width) + c) * 3 + 2] = row_buf[c * 3 + 0]; /* B */
        }
    }
    free(row_buf);
    fclose(f);
    return pixels;
}

static int write_bmp_gray(const char *path, const unsigned char *gray, int width, int height)
{
    int row_stride = (width + 3) & ~3;
    BMPFileHeader fh;
    BMPInfoHeader ih;

    memset(&fh, 0, sizeof(fh));
    memset(&ih, 0, sizeof(ih));

    /* 8-bit grayscale uses a 256-entry colour table */
    int color_table_size = 256 * 4;
    fh.bfType    = 0x4D42;
    fh.bfOffBits = sizeof(fh) + sizeof(ih) + color_table_size;
    fh.bfSize    = fh.bfOffBits + row_stride * height;

    ih.biSize     = sizeof(ih);
    ih.biWidth    = width;
    ih.biHeight   = height; /* positive = bottom-up */
    ih.biPlanes   = 1;
    ih.biBitCount = 8;
    ih.biCompression = 0;
    ih.biSizeImage   = row_stride * height;

    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }

    fwrite(&fh, sizeof(fh), 1, f);
    fwrite(&ih, sizeof(ih), 1, f);

    /* write greyscale palette */
    for (int i = 0; i < 256; i++) {
        unsigned char entry[4] = { (unsigned char)i, (unsigned char)i, (unsigned char)i, 0 };
        fwrite(entry, 1, 4, f);
    }

    unsigned char *row_buf = calloc(row_stride, 1);
    for (int r = height - 1; r >= 0; r--) { /* bottom-up */
        memcpy(row_buf, gray + r * width, width);
        fwrite(row_buf, 1, row_stride, f);
    }
    free(row_buf);
    fclose(f);
    return 0;
}

/* ── Helpers ────────────────────────────────────────────────────────────── */
static void build_output_path(const char *input, const char *suffix, char *out, size_t sz)
{
    const char *dot = strrchr(input, '.');
    if (!dot) dot = input + strlen(input);
    size_t base_len = (size_t)(dot - input);
    if (base_len >= sz) base_len = sz - 1;
    strncpy(out, input, base_len);
    out[base_len] = '\0';
    strncat(out, suffix, sz - base_len - 1);
}

static double get_time_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ── Main ───────────────────────────────────────────────────────────────── */
int main(int argc, char *argv[])
{
    if (argc < 2) { fprintf(stderr, "Usage: %s <input.bmp>\n", argv[0]); return 1; }
    const char *input_path = argv[1];

    double t_start = get_time_sec();

    /* 1. Read BMP */
    int width, height;
    unsigned char *rgb = read_bmp(input_path, &width, &height);
    if (!rgb) return 1;

    int npix = width * height;

    /* 2. RGB → Grayscale */
    unsigned char *gray = malloc(npix);
    if (!gray) { fprintf(stderr, "malloc failed.\n"); free(rgb); return 1; }
    for (int i = 0; i < npix; i++) {
        double val = 0.299 * rgb[i*3+0] + 0.587 * rgb[i*3+1] + 0.114 * rgb[i*3+2];
        gray[i] = (unsigned char)(val + 0.5);
    }
    free(rgb);

    /* 3 & 4. Sobel edge detection */
    unsigned char *edge = calloc(npix, 1);
    if (!edge) { fprintf(stderr, "malloc failed.\n"); free(gray); return 1; }

    /* Gx and Gy Sobel masks */
    int Gx[3][3] = { {-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1} };
    int Gy[3][3] = { {-1,-2,-1}, { 0, 0, 0}, { 1, 2, 1} };
    const int threshold = 100;

    for (int r = 1; r < height - 1; r++) {
        for (int c = 1; c < width - 1; c++) {
            int gx = 0, gy = 0;
            for (int dr = -1; dr <= 1; dr++)
                for (int dc = -1; dc <= 1; dc++) {
                    int p = gray[(r + dr) * width + (c + dc)];
                    gx += Gx[dr+1][dc+1] * p;
                    gy += Gy[dr+1][dc+1] * p;
                }
            int mag = abs(gx) + abs(gy);
            edge[r * width + c] = (mag >= threshold) ? 255 : 0;
        }
    }
    free(gray);

    /* 5. Write output */
    char out_path[1024];
    build_output_path(input_path, "_edge_seq.bmp", out_path, sizeof(out_path));
    write_bmp_gray(out_path, edge, width, height);
    free(edge);

    double ts = get_time_sec() - t_start;

    printf("Input image  : %s\n", input_path);
    printf("Dimensions   : %d x %d\n", width, height);
    printf("Threshold    : %d\n", threshold);
    printf("Ts           : %.6f s\n", ts);
    printf("Output image : %s\n", out_path);

    return 0;
}
