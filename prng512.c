#include "prng512.h"

/*
* prng512 is a simple library that generates random numbers via the xoshiro256++ algorithim
* implemented with AVX512F intrinsics to allow for 8 lanes of values to be generated simulatniously.
*
* This library is meant to be used with MPI or OpenMP and seeded with the number of processes and the id
* of each process. This then creates a struct of four vector registers that is fed into the next() to generate
* randomized values.
*
* This library also includes helper methods that provide limits on the random values produced, for ease of implementation.
* Additionally, methods are included that also convert the type of vector register produced into what is needed for your implementation.
*
* prng512 was made by Ryan Deaton (rad53@calvin.edu) at Calvin University for use in Monte Carlo Simulations.
*
* prng512 was designed with Xeon Phi X200 "Knights Landing" in mind, and as such only requires AVX512F
*
* Credit for this algorithim design is to David Blackman and Sebastiano Vigna (vigna@acm.org) for their implementation of 
* the xoshiro256++ algorithim, and SplitMix64 which are both implemented here in vectorized forms.
*
*/


/**
 * @brief function that provides a rotation on the vector by the K value
 *
 * @param x is a vector register of type __mm512i that will be rotated
 * @param k is the number of bits rotated by
 * 
 * @returns __mm512i vector that is rotated by k from the x parameter
 *  
 */
static inline __m512i rotl(const __m512i x, int k) {
    return _mm512_or_si512(
        _mm512_slli_epi64(x, k),
        _mm512_srli_epi64(x, 64 - k)
    );
}

/**
 * @brief initializes a prng512 object for use in future random number generation
 *
 * @param numprocesses is the number of processes the program is being run with.
 * @param id is the id of the current process
 * 
 * @returns prng512 object that is initialized with base values, prepared for random number generation
 */
prng512 init_prng512(int numProcesses, int id) {
    /*
    * This is a version of the splitmix64 rng by sebastiano vigna (vigna@acm.org)
    * That is seeded by the num of processes and process id to ensure a different starting point for each processes stream.
    */


    // init the buffer and create the seed from the process specific values
    uint64_t x = numProcesses + id;
    uint64_t buffer[4][8] __attribute__((aligned(64))); // 64 bit alligned for quick load step.

    // fill the buffer with random seeded values.
    for (int i = 0; i < 8; i++) {
        for (int g = 0; g < 4; g++) {
            uint64_t z = (x += 0x9e3779b97f4a7c15);
	        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
	        z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
	        buffer[g][i] = z ^ (z >> 31);
        }
    }

    prng512 randomNumberGenerator;
    randomNumberGenerator.s0 = _mm512_load_si512((__m512i*) buffer[0]);
    randomNumberGenerator.s1 = _mm512_load_si512((__m512i*) buffer[1]);
    randomNumberGenerator.s2 = _mm512_load_si512((__m512i*) buffer[2]);
    randomNumberGenerator.s3 = _mm512_load_si512((__m512i*) buffer[3]);

    return randomNumberGenerator;
}

/**
 * @brief computes 8 random 64 bit ints for an entire vector register simultaniously
 *
 * @param rng is a prng512 struct that has initialized vector registers contained within.
 * 
 * @returns a __mm512i vector register that contains 8 random 64 bit integers.
 */
__m512i next(prng512 *rng) {
    const __m512i result = _mm512_add_epi64(rotl(_mm512_add_epi64(rng->s0,rng->s3), 23), rng->s0);
    const __m512i t = _mm512_slli_epi64(rng->s1, 17);

    rng->s2 = _mm512_xor_si512(rng->s2, rng->s0);
    rng->s3 = _mm512_xor_si512(rng->s3, rng->s1);
    rng->s1 = _mm512_xor_si512(rng->s1, rng->s2);
    rng->s0 = _mm512_xor_si512(rng->s0, rng->s3);

    rng->s2 = _mm512_xor_si512(rng->s2, t);

    rng->s3 = rotl(rng->s3, 45);

    return result;
}

/**
 * @brief gets a vector register of 8 64bit ints normalized between min and max.
 *
 * @param rng is a prng512 struct that has initialized vector registers contained within.
 * @param min is the minimum value of the normalized range (inclusive)
 * @param max is the maximum value of the normalized range (inclusive)
 * 
 * @returns a __mm512i vector register that contains 8 random 64 bit integers within the range of [min, max]
 * 
 * NOTE: No intrinsics exist for the modulo steps for this function, and as such it is unloaded & done serially.
 */
__m512i nextr(prng512 *rng, long min, long max) {
    if (min >= max) {
        // if range is invalid, just return a 0 vector.
        return _mm512_setzero_si512();
    }

    // get a full range int random vector.
    __m512i result = next(rng);
    uint64_t range = max - min + 1;

    uint64_t values[8] __attribute__((aligned(64)));
    _mm512_store_si512((__m512i*) values, result);

    for(int i = 0; i < 8; i++) {
        values[i] = (values[i] % range) + min;
    }

    return _mm512_load_si512((__m512i*) values);
}


/**
 * @brief gets a vector register of 8 doubles normalized between min and max and converted to double.
 *
 * @param rng is a prng512 struct that has initialized vector registers contained within.
 * @param min is the minimum value of the normalized range (inclusive)
 * @param max is the maximum value of the normalized range (inclusive)
 * 
 * @returns a __mm512i vector register that contains 8 random doubles within the range of [min, max]
 */
__m512d nextd(prng512 *rng, double min, double max) {
    if (min >= max) {
        return _mm512_setzero_pd();
    }
    double range = max - min;

    __m512i result = next(rng);

    uint64_t values[8] __attribute__((aligned(64)));
    _mm512_store_si512((__m512i*) values, result);

    double doubles[8] __attribute__((aligned(64)));
    for (int i = 0; i < 8; i++) {
        doubles[i] = (double)values[i];
    }

    __m512d resultd = _mm512_load_pd(doubles);

    // normalize the range from 0 to 1
    __m512d normalized = _mm512_mul_pd(
        resultd,
        _mm512_set1_pd(5.42101086242752217e-20) // 1.0 / 2^64
    );

    __m512d rangeRegister = _mm512_set1_pd(range);
    return _mm512_fmadd_pd(normalized, rangeRegister, _mm512_set1_pd(min)); // [0,1] (normalized * range) + minimum.
}


/**
 * @brief gets a vector register of 16 floats normalized between min and max and converted to double.
 *
 * @param rng is a prng512 struct that has initialized vector registers contained within.
 * @param min is the minimum value of the normalized range (inclusive)
 * @param max is the maximum value of the normalized range (inclusive)
 * 
 * @returns a __mm512 vector register that contains 16 random floats within the range of [min, max]
 */
__m512 nextf(prng512 *rng, float min, float max) {
    if (min >= max) {
        return _mm512_setzero_ps();
    }
    float range = max - min;

    __m512i result1 = next(rng);
    __m512i result2 = next(rng);

    uint64_t values[16] __attribute__((aligned(64)));
    _mm512_store_si512((__m512i*) &values[0], result1); // first set of random ints
    _mm512_store_si512((__m512i*) &values[8], result2); // second set of random ints.

    float floats[16] __attribute__((aligned(64)));
    for (int i = 0; i < 16; i++) {
        floats[i] = (float)values[i];
    }

    __m512 resultf = _mm512_load_ps(floats);

    // normalize the range from 0 to 1
    __m512 normalized = _mm512_mul_ps(
        resultf,
        _mm512_set1_ps(5.42101086242752217e-20f) // 1.0 / 2^64
    );

    __m512 rangeRegister = _mm512_set1_ps(range);
    return _mm512_fmadd_ps(normalized, rangeRegister, _mm512_set1_ps(min)); // [0,1] (normalized * range) + minimum.
}

/**
 * @brief gets an array of 8 random long int values.
 *
 * @param rng is a prng512 struct that has initialized vector registers contained within.
 * @param min is the minimum value of the normalized range (inclusive)
 * @param max is the maximum value of the normalized range (inclusive)
 * @param result is an array that will be overwritten with the random values
 * 
 * @returns an array of 8 random integers between min and max inclusive.
 */
void getrInts(prng512 *rng, long min, long max, long* result) {
    __m512i res = nextr(rng, min, max);
    _mm512_storeu_si512((__m512i*) result, res);
    return;
}

/**
 * @brief gets an array of 8 random float values.
 *
 * @param rng is a prng512 struct that has initialized vector registers contained within.
 * @param min is the minimum value of the normalized range (inclusive)
 * @param max is the maximum value of the normalized range (inclusive)
 * @param result is an array that will be overwritten with the random values
 * 
 * @returns an array of 8 random floats between min and max inclusive.
 */
void  getrFloats(prng512 *rng, float min, float max, float* result) {
    __m512 res = nextf(rng, min, max);
    _mm512_storeu_ps(result, res);
    return;
}

/**
 * @brief gets an array of 8 random double values.
 *
 * @param rng is a prng512 struct that has initialized vector registers contained within.
 * @param min is the minimum value of the normalized range (inclusive)
 * @param max is the maximum value of the normalized range (inclusive)
 * @param result is an array that will be overwritten with the random values
 * 
 * @returns an array of 8 random doubles between min and max inclusive.
 */
void getrDoubles(prng512 *rng, double min, double max, double* result) {
    __m512d res = nextd(rng, min, max);
    _mm512_storeu_pd(result, res);
    return;
}