# Image Edge Detection – MPI Parallel Implementation

Four C programs for BMP edge detection using the Sobel operator: one sequential and three MPI parallel implementations.

---

## Programs

| Program | File | Distribution |
|---|---|---|
| `ImageEdgeDetection_Seq` | `ImageEdgeDetection_Seq/seq.c` | Sequential |
| `ImageEdgeDetection_P1` | `ImageEdgeDetection_P1/p1.c` | Row block |
| `ImageEdgeDetection_P2` | `ImageEdgeDetection_P2/p2.c` | Column block |
| `ImageEdgeDetection_P3` | `ImageEdgeDetection_P3/p3.c` | 2D block-cyclic |

---

## Compilation

```bash
# Sequential
gcc -O2 -o ImageEdgeDetection_Seq ImageEdgeDetection_Seq/seq.c -lm

# Parallel
mpicc -O2 -o ImageEdgeDetection_P1 ImageEdgeDetection_P1/p1.c -lm
mpicc -O2 -o ImageEdgeDetection_P2 ImageEdgeDetection_P2/p2.c -lm
mpicc -O2 -o ImageEdgeDetection_P3 ImageEdgeDetection_P3/p3.c -lm
```

---

## Execution

```bash
./ImageEdgeDetection_Seq input.bmp

mpirun -np 4 ./ImageEdgeDetection_P1 input.bmp
mpirun -np 4 ./ImageEdgeDetection_P2 input.bmp
mpirun -np 4 ./ImageEdgeDetection_P3 input.bmp
```

---

## Input Requirements

- 24-bit uncompressed BMP (RGB).
- Any resolution; BMP row padding and bottom-up storage are handled automatically.

---

## Output Naming

Output files are written beside the input image:

| Program | Output filename |
|---|---|
| Seq | `<name>_edge_seq.bmp` |
| P1 | `<name>_edge_p1.bmp` |
| P2 | `<name>_edge_p2.bmp` |
| P3 | `<name>_edge_p3.bmp` |

The original input file is never modified.

---

## Algorithm

1. **RGB → Grayscale**: `Gray = 0.299R + 0.587G + 0.114B` (rounded to nearest integer).
2. **MPI_Barrier** after grayscale conversion in all parallel programs.
3. **Sobel edge detection** using Gx and Gy 3×3 masks; magnitude = `|Gx| + |Gy|`.
4. **Threshold** = 100. Pixels with magnitude ≥ 100 → 255 (white), others → 0 (black).
5. Border pixels (outermost row/column) are always set to 0.

---

## Distribution Methods

### P1 – Row Block
Image rows are divided into contiguous blocks, one per process (with the remainder rows given to earlier processes). Neighboring rows are exchanged via non-blocking MPI sends/receives before Sobel.

### P2 – Column Block
Image columns are divided into contiguous blocks. Each process's column block is packed into a contiguous buffer before scatter and after gather (since columns are non-contiguous in row-major memory). Neighboring columns are exchanged as halo vectors.

### P3 – 2D Block-Cyclic
Processes are arranged in a near-square grid (e.g., 2×2 for 4 processes). The image is divided into 32×32 pixel blocks distributed cyclically across the grid. After parallel grayscale conversion, rank 0 gathers and broadcasts the full grayscale image so every process can apply Sobel with correct 3×3 neighborhoods across all block boundaries.

---

## Timing Methodology

All times use `MPI_Wtime()`.

### Sequential (`Seq`)
`Ts` = total wall time: BMP read + grayscale + Sobel + BMP write.

### Parallel (`P1`, `P2`, `P3`)
Each parallel program first runs the full sequential algorithm at rank 0 to measure `Ts` as an in-program baseline. It then runs the parallel computation and measures:

| Metric | Definition |
|---|---|
| `Ts` | Sequential baseline (read + gray + Sobel + write, rank 0) |
| Sequential time | Serial I/O within the parallel run (output write, rank 0) |
| Parallel time | Grayscale conversion + Sobel (MPI_MAX across ranks) |
| Communication time | Scatter + halo exchange + Gather (MPI_MAX across ranks) |
| `Tp` | Total parallel wall time (MPI_MAX across ranks) |
| `Sp = Ts / Tp` | Speedup |
| `E = Sp / p` | Efficiency |
| `Comm/Comp = t_comm / (t_seq + t_par)` | Communication-to-computation ratio |

`MPI_Reduce` with `MPI_MAX` is used for all inter-process timing aggregation.
