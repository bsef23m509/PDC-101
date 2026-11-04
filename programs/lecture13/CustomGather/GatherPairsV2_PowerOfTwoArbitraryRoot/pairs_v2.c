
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

    if (p < 2 || (p & (p - 1)) != 0 ||
        r < 0 || r >= p)
    {
        printf("Error: p must be a power of 2 and 0 <= r < p.\n");
        return 1;
    }

    int distance = 1;
    int round = 1;

    while (distance < p)
    {
        printf("\nRound %d (distance = %d):\n", round, distance);

        for (int sender_v = distance; sender_v < p;
             sender_v += 2 * distance)
        {
            int receiver_v = sender_v - distance;

            int sender   = (sender_v + r) % p;
            int receiver = (receiver_v + r) % p;

            printf("%d -> %d\n", sender, receiver);
        }

        distance *= 2;
        round++;
    }

    return 0;
}
