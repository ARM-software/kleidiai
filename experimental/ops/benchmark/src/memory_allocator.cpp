//
// SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// SPDX-License-Identifier: Apache-2.0
//

#ifndef __APPLE__
#include <malloc.h>
#endif

#include <stdio.h>
#include <stdlib.h>

#ifdef ENABLE_VICIOUS_PAGE_ALLOCATION
#include <sys/mman.h>
#include <unistd.h>

static size_t get_page_size() {
  static const size_t page_size = [](){
    const long ps = sysconf(_SC_PAGE_SIZE);
    if (ps <= 0) {
      fprintf(stderr, "Unable to determine page size\n");
      exit(EXIT_FAILURE);
    }
    return static_cast<size_t>(ps);
  }();

  return page_size;
}
#endif

#include "utils.hpp"

void *allocate_aligned_memory(size_t alignment, size_t size) {
#if defined(_WIN32)
    // Allocator rejects zero-byte requests.
    void *r = _aligned_malloc(size == 0 ? 1 : size, alignment);
#elif defined(__APPLE__)
    size_t real_size = roundup(size, alignment);

    void *r=aligned_alloc(alignment, real_size);
#else
#ifdef ENABLE_VICIOUS_PAGE_ALLOCATION
    // "Vicious" allocaton policy - round the provided size up to the next page, and provide a pointer offset such
    // that overreading or overwriting will stray into invalid memory.

    const size_t page_size = get_page_size();
    const size_t aligned_size = ((size + page_size-1) / page_size) * page_size;
    // Track allocations - we need to provide our own addresses to make sure there are gaps.
    static size_t base_offset=0;

    void *aligned_ptr = mmap((void *)(0xf00000000000 + base_offset), aligned_size, PROT_READ | PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    void *r;

    base_offset += (aligned_size + page_size);

    const size_t offset = size % page_size;

    if (offset) {
        r = static_cast<unsigned char *>(aligned_ptr) + (page_size - offset);
        printf("Allocating %zu bytes, offset=%zu, pointer=%p\n", size, offset, r);
    } else {
        r = aligned_ptr;
        printf("Size already aligned: %zu bytes, pointer=%p\n", size, r);
    }
#else
    void *r=memalign(alignment, size);
#endif // ENABLE_VICIOUS_PAGE_ALLOCATION
#endif // _WIN32 / __APPLE__

    if (r == nullptr) {
        printf("Memory allocation error.\n");
        exit(1);
    }

    return r;
}

void free_aligned_memory(void *ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#elif defined(ENABLE_VICIOUS_PAGE_ALLOCATION)
    // Leak for now - would need a table to do this properly.
#else
    free(ptr);
#endif
}
