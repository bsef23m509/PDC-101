#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BUCKET_COUNT = 10 };

static int bucket_index(int value, int min, long long range)
{
    return (int)(((long long)value - min) * BUCKET_COUNT / range);
}

static void bucket_sort(int *array, int n, int *buckets)
{
    int min = array[0], max = array[0];
    for (int i = 1; i < n; i++)
    {
        if (array[i] < min)
            min = array[i];
        if (array[i] > max)
            max = array[i];
    }

    long long range = (long long)max - min + 1;
    int counts[BUCKET_COUNT] = {0};
    int offsets[BUCKET_COUNT];
    for (int i = 0; i < n; i++)
        counts[bucket_index(array[i], min, range)]++;

    int offset = 0;
    for (int b = 0; b < BUCKET_COUNT; b++)
    {
        offsets[b] = offset;
        offset += counts[b];
        counts[b] = 0;
    }
    for (int i = 0; i < n; i++)
    {
        int b = bucket_index(array[i], min, range);
        buckets[offsets[b] + counts[b]++] = array[i];
    }

    for (int b = 0; b < BUCKET_COUNT; b++)
    {
        int *bucket = buckets + offsets[b];
        for (int i = 1; i < counts[b]; i++)
        {
            int key = bucket[i];
            int j = i;
            while (j > 0 && bucket[j - 1] > key)
            {
                bucket[j] = bucket[j - 1];
                j--;
            }
            bucket[j] = key;
        }
    }

    memcpy(array, buckets, n * sizeof(int));
}

int main(int argc, char *argv[])
{
    int n = argc == 2 ? atoi(argv[1]) : 0;
    if (n <= 0)
    {
        printf("Usage: ./sbs <n>\n");
        return 1;
    }

    int *array = malloc(n * sizeof(int));
    int *buckets = malloc(n * sizeof(int));
    if (array == NULL || buckets == NULL)
    {
        free(array);
        free(buckets);
        return 1;
    }

    srand(12345);
    for (int i = 0; i < n; i++)
        array[i] = rand() % 100;

    if (n <= 20)
    {
        printf("Initial array:");
        for (int i = 0; i < n; i++)
            printf(" %d", array[i]);
        printf("\n");
    }

    clock_t start = clock();
    bucket_sort(array, n, buckets);
    clock_t end = clock();
    free(buckets);

    for (int i = 1; i < n; i++)
    {
        if (array[i - 1] > array[i])
        {
            fprintf(stderr, "Sorting failed.\n");
            free(array);
            return 1;
        }
    }

    if (n <= 20)
    {
        printf("Sorted array:");
        for (int i = 0; i < n; i++)
            printf(" %d", array[i]);
        printf("\n");
    }

    printf("Sequential time (ts): %.9f seconds\n",
           (double)(end - start) / CLOCKS_PER_SEC);
    free(array);
    return 0;
}
