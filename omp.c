/*
 * Conway's Game of Life — OpenMP Implementation
 * ===============================================
 * Author: [Your Name]
 *
 * PARALLELIZATION STRATEGY:
 * - A single process manages the full grid in memory.
 * - The nested loop over rows is parallelized with #pragma omp parallel for.
 * - schedule(static) distributes rows evenly across threads at compile time.
 * - Two grids are used (double buffering) to avoid race conditions.
 *   Threads read from grid[] and write to new_grid[] — no conflicts.
 *
 * THREAD MANAGEMENT:
 * - Thread count set via OMP_NUM_THREADS env variable or omp_set_num_threads().
 * - private(i,j,n) ensures loop variables are per-thread.
 * - shared(grid, new_grid, rows, cols) means all threads see the same arrays.
 * - Implicit barrier after #pragma omp parallel for syncs all threads before swap.
 *
 * SYNCHRONIZATION:
 * - No explicit locks needed: read-only from grid[], write-only to new_grid[].
 *   Each cell in new_grid[] is written by exactly one thread.
 *
 * COMPILATION: gcc -O2 -fopenmp -o gol_omp gol_omp.c
 * USAGE: OMP_NUM_THREADS=4 ./gol_omp input.csv rows cols generations
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define G(grid,r,c) (grid)[(r)*(cols)+(c)]

int count_neighbors(int *grid, int row, int col,
                      int rows, int cols) {
    int count = 0;
    for (int dr = -1; dr <= 1; dr++)
      for (int dc = -1; dc <= 1; dc++) {
        if (dr == 0 && dc == 0) continue;
        int r = (row + dr + rows) % rows;  // toroidal wrap
        int c = (col + dc + cols) % cols;
        count += G(grid, r, c);
      }
    return count;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        printf("Usage: %s file rows cols gens\n", argv[0]);
        return 1;
    }
    char *filename = argv[1];
    int rows = atoi(argv[2]);
    int cols = atoi(argv[3]);
    int gens = atoi(argv[4]);

    int *grid     = (int *)calloc(rows * cols, sizeof(int));
    int *new_grid = (int *)calloc(rows * cols, sizeof(int));

    /* Read CSV */
    FILE *f = fopen(filename, "r");
    if (!f) { perror("fopen"); return 1; }
    for (int i = 0; i < rows; i++)
      for (int j = 0; j < cols; j++)
        fscanf(f, "%d%*c", &G(grid, i, j));
    fclose(f);

    /* Evolve for 'gens' generations */
    for (int gen = 0; gen < gens; gen++) {

#pragma omp parallel for schedule(static) \
        shared(grid, new_grid, rows, cols) \
        private(i, j)
        for (int i = 0; i < rows; i++) {
          for (int j = 0; j < cols; j++) {
            int n = count_neighbors(grid, i, j, rows, cols);
            if (G(grid, i, j) == 1)
                G(new_grid, i, j) = (n == 2 || n == 3) ? 1 : 0;
            else
                G(new_grid, i, j) = (n == 3) ? 1 : 0;
          }
        }
        /* Swap grid pointers — O(1), no memcpy needed */
        int *tmp = grid; grid = new_grid; new_grid = tmp;
    }

    /* Write output CSV */
    f = fopen("output.csv", "w");
    for (int i = 0; i < rows; i++) {
      for (int j = 0; j < cols; j++) {
        if (j) fprintf(f, ",");
        fprintf(f, "%d", G(grid, i, j));
      }
      fprintf(f, "\n");
    }
    fclose(f);

    free(grid); free(new_grid);
    return 0;
}
