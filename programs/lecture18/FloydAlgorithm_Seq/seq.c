
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define INF 999999

void printMatrix(int n, int dist[n][n])
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            if (dist[i][j] == INF)
                printf("INF ");
            else
                printf("%3d ", dist[i][j]);
        }
        printf("\n");
    }
}

int main(int argc, char *argv[])
{
    if (argc != 2)
    {
        printf("Usage: ./p <n>\n");
        return 1;
    }

    int n = atoi(argv[1]);

    if (n <= 0)
    {
        printf("n must be greater than 0\n");
        return 1;
    }

    int (*dist)[n] = malloc(n * sizeof(*dist));

    if (dist == NULL)
        return 1;

    srand(12345);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            if (i == j)
                dist[i][j] = 0;
            else
                dist[i][j] = rand() % 20 + 1;
        }
    }

    if (n < 5)
    {
        printf("Initial Matrix:\n");
        printMatrix(n, dist);
    }

    clock_t start = clock();

    for (int k = 0; k < n; k++)
    {
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                if (dist[i][k] + dist[k][j] < dist[i][j])
                    dist[i][j] = dist[i][k] + dist[k][j];
            }
        }
    }

    clock_t end = clock();

    if (n < 5)
    {
        printf("\nFinal Matrix:\n");
        printMatrix(n, dist);
    }

    printf("\nSequential Time: %f seconds\n",
           (double)(end - start) / CLOCKS_PER_SEC);

    free(dist);

    return 0;
}
