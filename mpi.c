/*
 * Conway's Game of Life — MPI Implementation
 * ============================================
 * Author: [Your Name]
 *
 * PARALLELIZATION STRATEGY:
 * - The grid is divided into horizontal strips (row bands).
 * - Each MPI process owns (total_rows / nprocs) rows.
 * - Before each generation, processes exchange HALO (ghost) rows
 *   with their top and bottom neighbors using MPI_Sendrecv.
 * - This avoids deadlock and ensures boundary cells are computed correctly.
 *
 * EDGE CASES:
 * - Last process may get extra rows if total_rows % nprocs != 0.
 * - Top process (rank 0) has no top neighbor → wrap to last process (toroidal).
 * - Bottom process has no bottom neighbor → wrap to rank 0 (toroidal).
 * - MPI_Sendrecv handles both send/recv simultaneously → no deadlock.
 *
 * COMPILATION: mpicc -O2 -o gol_mpi gol_mpi.c
 * USAGE: mpirun -np 4 ./gol_mpi input.csv rows cols generations
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

int *alloc_grid(int rows, int cols) {
    return (int *)calloc(rows * cols, sizeof(int));
}
#define G(grid,r,c) (grid)[(r)*(cols)+(c)]

int count_neighbors(int *grid, int row, int col,
                      int local_rows, int cols) {
    int count = 0, dr, dc, r, c;
    for (dr = -1; dr <= 1; dr++)
      for (dc = -1; dc <= 1; dc++) {
        if (dr == 0 && dc == 0) continue;
        r = row + dr;
        c = (col + dc + cols) % cols;  // wrap columns
        if (r < 0 || r >= local_rows + 2) continue; // +2 for ghost rows
        count += G(grid, r, c);
      }
    return count;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 5) {
        if (rank == 0) printf("Usage: %s file rows cols gens\n", argv[0]);
        MPI_Finalize(); return 1;
    }

    char *filename = argv[1];
    int rows = atoi(argv[2]);
    int cols = atoi(argv[3]);
    int gens = atoi(argv[4]);

    /* Distribute rows evenly, last rank gets remainder */
    int base = rows / size;
    int extra = rows % size;
    int *sendcounts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));
    int offset = 0;
    for (int i = 0; i < size; i++) {
        sendcounts[i] = (base + (i < extra ? 1 : 0)) * cols;
        displs[i] = offset;
        offset += sendcounts[i];
    }
    int local_rows = sendcounts[rank] / cols;

    /* Rank 0 reads the CSV */
    int *full_grid = NULL;
    if (rank == 0) {
        full_grid = alloc_grid(rows, cols);
        FILE *f = fopen(filename, "r");
        if (!f) { perror("fopen"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int i = 0; i < rows; i++)
          for (int j = 0; j < cols; j++) {
            fscanf(f, "%d%*c", &G(full_grid, i, j));
          }
        fclose(f);
    }

    /* local_grid has 2 extra ghost rows (top + bottom halo) */
    int *local_grid = alloc_grid(local_rows + 2, cols);
    int *local_new  = alloc_grid(local_rows + 2, cols);

    /* Scatter actual data into rows 1..local_rows of local_grid */
    MPI_Scatterv(full_grid, sendcounts, displs, MPI_INT,
                 local_grid + cols,  /* skip ghost row 0 */
                 local_rows * cols, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) free(full_grid);

    int top    = (rank - 1 + size) % size;  // neighbor above
    int bottom = (rank + 1) % size;         // neighbor below

    for (int gen = 0; gen < gens; gen++) {
        /* Exchange halo rows */
        MPI_Sendrecv(
            local_grid + 1 * cols, cols, MPI_INT, top, 0,
            local_grid + (local_rows+1)*cols, cols, MPI_INT, bottom, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(
            local_grid + local_rows*cols, cols, MPI_INT, bottom, 1,
            local_grid, cols, MPI_INT, top, 1,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        /* Compute next generation for local rows */
        for (int i = 1; i <= local_rows; i++)
          for (int j = 0; j < cols; j++) {
            int n = count_neighbors(local_grid, i, j, local_rows, cols);
            if (G(local_grid,i,j) == 1)
                G(local_new,i,j) = (n==2||n==3) ? 1 : 0;
            else
                G(local_new,i,j) = (n==3) ? 1 : 0;
          }

        /* Swap grids */
        int *tmp = local_grid; local_grid = local_new; local_new = tmp;
    }

    /* Gather back to rank 0 */
    int *result = NULL;
    if (rank == 0) result = alloc_grid(rows, cols);
    MPI_Gatherv(local_grid + cols, local_rows * cols, MPI_INT,
                result, sendcounts, displs, MPI_INT, 0, MPI_COMM_WORLD);

    /* Write output */
    if (rank == 0) {
        FILE *f = fopen("output.csv", "w");
        for (int i = 0; i < rows; i++) {
          for (int j = 0; j < cols; j++) {
            if (j) fprintf(f, ",");
            fprintf(f, "%d", G(result, i, j));
          }
          fprintf(f, "\n");
        }
        fclose(f);
        free(result);
    }

    free(local_grid); free(local_new);
    free(sendcounts); free(displs);
    MPI_Finalize();
    return 0;
}
