# Random Number Generation with 512bit SIMD Instructions

This library provides valuable abstractions for the generation of random numbers using AVX512 and the xorishro256++ algorithim.
These abstractions can be dropped in directly for many other random number generation techniques, with very good performance.

I credit David Blackman and Sebastiano Vigna (https://prng.di.unimi.it/) for the original non-vectorized code for both the xorishro256++ and SplitMix64 algorithims.
They have a lot of information on the statistical properties of these algorithims being used, I use SplitMix64 to feed the seed for the start of the xorishro256++ algorithim.

# 🧰 Features

This Project Features:
  - AVX512F Intrinsics
  - xorishro256++ and SplitMix64 Algorithims
  - Abstractions to Vector Registers and array output
  - MPI Design Ideology for highly-parallel applications

I want to add:
  - Abstractions for requesting N random values and storing them in an array
  - Additional abstractions for full range values for doubles and floats
  - Abstractions for other types, chars, shorts, long long ints, etc.
  - An extra initialization for cases not run in parallel.


# 🛠️ Usage
The functions included with this have simplistic usage, with a more abstracted set of functions that 
use an in/out array variable to fill with values, and a less abstracted set of functions that return
the intrinsic vector register types for use with other intrinics outside of this library.

Most of the functions have bounds included in the computations, other than one single implementation that produces
full size Uint64_t's, as this can be used as a direct drop in for other libraries that work similarly (like lcrng).

It is also worth nothing that the prng512 struct used needs to be initialized with the values of the number of running processes
and the id of the running process. Ensure that you have the prng512 object initialized using the initialization function before utilizing it
for correct seeding.

at compile time, this requires -mavx512f flag, and was designed with Xeon Phi X200 Socketed CPUS in mind!
There are some optimizations that could be found with future avx512 revisions, but they are not included in this code, as X200 does not include them.

# 📈 Performance

<img width="589" height="353" alt="image" src="https://github.com/user-attachments/assets/6e582fa7-1682-4a59-9e5e-eb267624bcd1" />

This testing was performed on a Xeon Phi 7250 Cpu with 1x process. results are made equal by making each of the other libraries compute
8 new randomized values for each iteration that the prng512() generated 8. The speedup compared to these other libraries is below.

<img width="589" height="353" alt="image" src="https://github.com/user-attachments/assets/35a3bf05-a107-4e55-9b4f-905a03ed5319" />



# 📫 Contact

If you use this code for a project or classroom work, let me know — I’d love to hear about it!

