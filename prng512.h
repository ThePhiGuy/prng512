#include <immintrin.h>
#include <stdint.h>

/*
* pcrng512 is a simple library that generates random numbers via the xoshiro256++ algorithim
* implemented with AVX512F intrinsics to allow for 8 lanes of values to be generated simulatniously.
*
* This library is meant to be used with MPI or OpenMP and seeded with the number of processes and the id
* of each process. This then creates a struct of four vector registers that is fed into the next() to generate
* randomized values.
*
* This library also includes helper methods that provide limits on the random values produced, for ease of implementation.
* Additionally, methods are included that also convert the type of vector register produced into what is needed for your implementation.
*
* pcrng512 was made by Ryan Deaton (rad53@calvin.edu) at Calvin University for use in Monte Carlo Simulations.
*
* prng512 was designed with Xeon Phi X200 "Knights Landing" in mind, and as such only requires AVX512F
*
*/

typedef struct {
    __m512i s0;
    __m512i s1;
    __m512i s2;
    __m512i s3;
} prng512;

prng512 init_prng512(int numProcesses, int id);

__m512i next(prng512 *rng);
__m512i nextr(prng512 *rng, long min, long max);
__m512d nextd(prng512 *rng, double min, double max);
__m512  nextf(prng512 *rng, float min, float max);

void getrInts(prng512 *rng, long min, long max, long* result);
void getrFloats(prng512 *rng,float min, float max, float* result);
void getrDoubles(prng512 *rng,double min, double max, double* result);