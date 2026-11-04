
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    if (argc != 3)
    {
        printf("Usage: %s <p> <r>\n", argv[0]);
        return 1;
    }

    int p = atoi(argv[1]);
    int r = atoi(argv[2]);

    if (p < 2 || r < 0 || r >= p)
    {
        printf("Error: p must be >= 2 and 0 <= r < p.\n");
        return 1;
    }

    int d = 0;
    while ((1 << d) < p) d++;

    for (int k = 0; k < d; k++)
    {
        int bit = 1 << k;
        printf("\nStep %d (bit %d):\n", k + 1, k);

        for (int v = 0; v < bit; v++)
        {
            int receiver_v = v | bit;
            if (receiver_v < p)
            {
                printf("%d -> %d\n",
                       (v + r) % p,
                       (receiver_v + r) % p);
            }
        }
    }

    return 0;
}
