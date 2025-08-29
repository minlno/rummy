/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <iostream>
#include <sys/mman.h>
#include <omp.h>

#include <faiss/IndexFlat.h>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/GpuIndexIVFFlat.h>
#include <faiss/gpu/StandardGpuResources.h>

int main() {
    size_t d = 64;      // dimension
    size_t nb = 100000000; // database size
    int nq = 10000;  // nb of queries
    int k = 4;

    std::mt19937 rng;
    std::uniform_real_distribution<> distrib;

    float* xq = new float[d * nq];

    size_t total_bytes = (size_t)d * (size_t)nb * sizeof(float);
    float* xb = (float*)mmap(
                NULL, total_bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1, 0);

    if (xb == MAP_FAILED) {
        perror("mmap failed");
        exit(1);
    }

/*
    for (int i = 0; i < nb; i++) {
        for (int j = 0; j < d; j++) {
            size_t idx = d * i + j;
            assert(idx < d * nb);
            xb[idx] = distrib(rng);
        }
        xb[d * i] += i / 1000.;
    }
*/
	#pragma omp parallel for
	for (size_t i = 0; i < nb; i++) {
    	std::mt19937 local_rng(rng());  // thread-local RNG
    	std::uniform_real_distribution<> local_distrib = distrib;

    	for (int j = 0; j < d; j++) {
        	size_t idx = d * i + j;
        	xb[idx] = local_distrib(local_rng);
    	}

    	xb[d * i] += i / 1000.0f;
	}

    for (int i = 0; i < nq; i++) {
        for (int j = 0; j < d; j++)
            xq[d * i + j] = distrib(rng);
        xq[d * i] += i / 1000.;
    }

    faiss::gpu::StandardGpuResources res;
    faiss::gpu::GpuIndexIVFFlatConfig config;
    config.device = 1;

    int nlist = 100;
    faiss::gpu::GpuIndexIVFFlat index_ivf(&res, d, nlist, faiss::METRIC_L2, config);

    index_ivf.verbose=true;

    assert(!index_ivf.is_trained);
    index_ivf.train(nb, xb);
    assert(index_ivf.is_trained);
    index_ivf.add(nb, xb); // add vectors to the index

    printf("is_trained = %s\n", index_ivf.is_trained ? "true" : "false");
    printf("ntotal = %ld\n", index_ivf.ntotal);

    { // search xq
        long* I = new long[k * nq];
        float* D = new float[k * nq];

        index_ivf.search(nq, xq, k, D, I);

        // print results
        printf("I (5 first results)=\n");
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < k; j++)
                printf("%5ld ", I[i * k + j]);
            printf("\n");
        }

        printf("I (5 last results)=\n");
        for (int i = nq - 5; i < nq; i++) {
            for (int j = 0; j < k; j++)
                printf("%5ld ", I[i * k + j]);
            printf("\n");
        }

        delete[] I;
        delete[] D;
    }

    //delete[] xb;
    munmap(xb, total_bytes);
    delete[] xq;

    return 0;
}
