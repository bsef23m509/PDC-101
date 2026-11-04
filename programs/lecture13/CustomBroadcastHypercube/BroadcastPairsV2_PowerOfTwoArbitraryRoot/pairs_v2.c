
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

    if (p < 2 || (p & (p - 1)) != 0 || r < 0 || r >= p)
    {
        printf("Error: p must be a power of 2 and 0 <= r < p.\n");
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
            int sender   = (v + r) % p;
            int receiver = ((v | bit) + r) % p;
            printf("%d -> %d\n", sender, receiver);
        }
    }

    return 0;
}
