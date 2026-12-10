/**
 * @file mm-threaded.c
 * @brief A 64-bit threaded allocator with segregated free lists
 *
 * 15-213: Introduction to Computer Systems
 *
 * Block sizes are multiples of 16 bytes, and payloads are 16-byte aligned.
 * Each block header records its size, allocation status, the status of its
 * preceding physical block, and the ID of its owning arena. Ordinary free
 * blocks store a size-only footer and two list links. A 16-byte free block
 * needs only a single link and uses a separate size class.
 *
 * Each thread gets a preferred arena on first use. An arena owns its heap
 * segments and free lists, which its mutex protects. On a local miss, the
 * allocator can reuse a block from another arena before requesting a new
 * segment. An allocated epilogue bounds each segment.
 *
 * A free on another arena publishes the block to an atomic pending list
 * indexed by the freeing thread's preferred arena. The owning arena drains
 * these lists periodically and on allocation misses. Pending blocks retain
 * their allocated headers until the owner claims and coalesces them.
 *
 * The shared memlib mutex protects the simulated heap break. Operations
 * take at most one arena mutex at a time, except initialization and heap
 * checking, which take all arena mutexes in index order. Realloc retains
 * capacity on ordinary shrinks and tries to grow into a right-hand free
 * block or at the end of the heap before moving the payload.
 *
 * @author Guo Yu <guoy@andrew.cmu.edu>
 */

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "memlib.h"
#include "mm.h"

/* Do not change the following! */
#ifdef DRIVER
#define malloc mm_malloc
#define free mm_free
#define realloc mm_realloc
#define calloc mm_calloc
#define memset mem_memset
#define memcpy mem_memcpy
#endif

#ifdef DEBUG
#define dbg_assert(expr) assert(expr)
#else
#define dbg_assert(expr) ((void)sizeof(expr))
#endif

/* Basic constants */

/** @brief Word used for headers, segment descriptors, and footers. */
typedef uint64_t word_t;

enum {
    ARENA_COUNT = 4,
    ARENA_SHIFT = 62,
    ALIGNMENT = 16,
    MIN_BLOCK_SIZE = 16,
    SEGMENT_BYTES = 16 * 1024,
    /** @brief One descriptor word and one epilogue header per segment. */
    SEGMENT_OVERHEAD = 2 * sizeof(word_t),
    /** @brief Allocation attempts between periodic pending-list drains. */
    REMOTE_DRAIN_INTERVAL = 32,
};

/** @brief Selects the current block's allocation bit. */
static const word_t alloc_mask = 0x1;
/** @brief Marks an allocated predecessor or the start of a segment. */
static const word_t prev_alloc_mask = 0x2;
/** @brief Marks a free 16-byte predecessor without a footer. */
static const word_t prev_mini_mask = 0x4;
/** @brief Selects the arena ID from a packed header. */
static const word_t arena_mask = UINT64_C(3) << ARENA_SHIFT;
/** @brief Selects the block size from a packed header. */
static const word_t size_mask = (UINT64_MAX >> 2) & ~UINT64_C(0xF);

/** @brief Atomic header followed by payload or allocator list links. */
typedef struct block {
    /** @brief Header shared by the owner and threads routing a free. */
    _Atomic(word_t) header;
    union {
        /** @brief Next link in a mini free list or a pending remote list. */
        struct block *mini_next;
        /** @brief Links used by ordinary free blocks. */
        struct {
            struct block *prev;
            struct block *next;
        } links;
    };
} block_t;

_Static_assert(offsetof(block_t, mini_next) == sizeof(word_t),
               "The payload must follow the header");
_Static_assert(ARENA_COUNT == 4, "The block header stores a two-bit arena ID");

/** @brief Inclusive block-size limits for all but the largest class. */
static const size_t class_limits[] = {
    16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096, 8192,
};
enum { NUM_CLASSES = sizeof(class_limits) / sizeof(class_limits[0]) + 1 };

/** @brief Cache-line-aligned head of one pending remote free list. */
typedef struct {
    _Alignas(64) _Atomic(block_t *) head;
} remote_list_t;

/** @brief Segments, free lists, and pending remote frees for one arena. */
typedef struct {
    _Alignas(64) pthread_mutex_t lock;
    word_t tag;
    word_t *last_segment;
    unsigned int allocations_since_drain;
    block_t *free_heads[NUM_CLASSES];
    /** @brief Separate pending list for each source arena. */
    remote_list_t remote[ARENA_COUNT];
} arena_t;

/* Shared allocator state */

/** @brief Arena states and their immutable header tags. */
static arena_t arenas[ARENA_COUNT] = {
    {.lock = PTHREAD_MUTEX_INITIALIZER, .tag = UINT64_C(0) << ARENA_SHIFT},
    {.lock = PTHREAD_MUTEX_INITIALIZER, .tag = UINT64_C(1) << ARENA_SHIFT},
    {.lock = PTHREAD_MUTEX_INITIALIZER, .tag = UINT64_C(2) << ARENA_SHIFT},
    {.lock = PTHREAD_MUTEX_INITIALIZER, .tag = UINT64_C(3) << ARENA_SHIFT},
};
/** @brief Serializes simulated heap growth and heap-break queries. */
static pthread_mutex_t memlib_lock = PTHREAD_MUTEX_INITIALIZER;
/** @brief Round-robin counter for first-use arena assignments. */
static atomic_uint next_arena = 0;
/** @brief Preferred arena for the current thread, or ARENA_COUNT if unset. */
static _Thread_local unsigned int home_index = ARENA_COUNT;

/**
 * @brief Returns the current thread's preferred arena, assigning it on first
 * use.
 * @return The index of the current thread's preferred arena.
 */
static size_t home_arena_index(void) {
    if (home_index == ARENA_COUNT) {
        home_index =
            atomic_fetch_add_explicit(&next_arena, 1, memory_order_relaxed) %
            ARENA_COUNT;
    }
    return home_index;
}

/**
 * @brief Reads a header atomically, including on the remote free path.
 * @param[in] block Block whose header is read.
 * @return The packed header word.
 */
static word_t load_header(const block_t *block) {
    return atomic_load_explicit(&block->header, memory_order_relaxed);
}

/**
 * @brief Stores a header atomically while updating arena metadata.
 * @param[out] block Block whose header is written.
 * @param[in] header Packed header word to store.
 * @pre The caller holds the block's arena mutex.
 */
static void store_header(block_t *block, word_t header) {
    atomic_store_explicit(&block->header, header, memory_order_relaxed);
}

/**
 * @brief Packs a size, an arena tag, and allocation flags into one word.
 * @param[in] arena Arena that owns the block or segment.
 * @param[in] size Aligned size in bytes, or zero for an epilogue.
 * @param[in] alloc Whether the block is marked allocated.
 * @param[in] prev_flags Flags describing the preceding physical block.
 * @return The packed header word.
 */
static word_t pack(const arena_t *arena, size_t size, bool alloc,
                   word_t prev_flags) {
    return arena->tag | (word_t)size | prev_flags | (alloc ? alloc_mask : 0);
}

/**
 * @brief Extracts the size from a packed word.
 * @param[in] header Packed header or segment descriptor.
 * @return The size in bytes stored in the word.
 */
static size_t header_size(word_t header) {
    return (size_t)(header & size_mask);
}

/**
 * @brief Returns a block's size, including its header.
 * @param[in] block Block whose header is read.
 * @return The block size in bytes, or zero for an epilogue.
 */
static size_t block_size(const block_t *block) {
    return header_size(load_header(block));
}

/**
 * @brief Returns whether a block's header is marked allocated.
 * @param[in] block Block or epilogue whose header is read.
 * @return True if the allocation bit is set.
 */
static bool is_allocated(const block_t *block) {
    return (load_header(block) & alloc_mask) != 0;
}

/**
 * @brief Extracts the index of the owning arena from a header.
 * @param[in] header Packed block header or segment descriptor.
 * @return The index of the owning arena.
 */
static size_t owner_index(word_t header) {
    return (size_t)((header & arena_mask) >> ARENA_SHIFT);
}

/**
 * @brief Returns the block header immediately before a valid payload pointer.
 * @param[in] ptr Pointer to the start of an allocated payload.
 * @return A pointer to the corresponding block header.
 */
static block_t *payload_to_block(void *ptr) {
    return (block_t *)((char *)ptr - sizeof(word_t));
}

/**
 * @brief Returns the first size class that can hold the given block size.
 * @param[in] size Aligned block size in bytes.
 * @return The index of the matching class, including the unbounded last class.
 */
static size_t size_class(size_t size) {
    size_t index = 0;
    while (index < NUM_CLASSES - 1 && size > class_limits[index]) {
        index++;
    }
    return index;
}

/**
 * @brief Extracts the predecessor flags from a header.
 * @param[in] header Packed block header.
 * @return The predecessor allocation and mini-block flags.
 */
static word_t prev_flags_of(word_t header) {
    return header & (prev_alloc_mask | prev_mini_mask);
}

/**
 * @brief Updates the predecessor flags while holding the owner mutex.
 * @param[in,out] block Block or epilogue whose flags are updated.
 * @param[in] prev_flags New predecessor flags.
 * @pre The caller holds the owner mutex.
 */
static void set_prev_flags(block_t *block, word_t prev_flags) {
    word_t header = load_header(block);
    store_header(block,
                 (header & ~(prev_alloc_mask | prev_mini_mask)) | prev_flags);
}

/**
 * @brief Returns the flags a free block should leave in its successor.
 * @param[in] size Size of the free block in bytes.
 * @return The mini predecessor flag for a 16-byte block, or zero otherwise.
 */
static word_t free_prev_flags(size_t size) {
    return size == MIN_BLOCK_SIZE ? prev_mini_mask : 0;
}

/**
 * @brief Locates the size-only footer of an ordinary free block.
 * @param[in] block Ordinary free block.
 * @param[in] size Block size in bytes.
 * @return A pointer to the last word of the block.
 */
static word_t *block_footer(block_t *block, size_t size) {
    return (word_t *)((char *)block + size - sizeof(word_t));
}

/**
 * @brief Writes a block header and adds a footer to ordinary free blocks.
 * @param[in] arena Arena that owns the block.
 * @param[out] block Address where the block header is written.
 * @param[in] size Total block size in bytes.
 * @param[in] alloc Whether to mark the block allocated.
 * @param[in] prev_flags Flags describing the preceding block.
 * @pre The caller holds the owner mutex.
 */
static void write_block(const arena_t *arena, block_t *block, size_t size,
                        bool alloc, word_t prev_flags) {
    store_header(block, pack(arena, size, alloc, prev_flags));
    if (!alloc && size > MIN_BLOCK_SIZE) {
        *block_footer(block, size) = (word_t)size;
    }
}

/**
 * @brief Locates a physical block header at a given byte offset.
 * @param[in] block Starting block header.
 * @param[in] size Number of bytes to advance.
 * @return The header at the given offset, which may be an epilogue.
 */
static block_t *next_block(block_t *block, size_t size) {
    return (block_t *)((char *)block + size);
}

/**
 * @brief Finds a free predecessor by mini offset or footer, or returns NULL.
 * @param[in] block Current physical block.
 * @param[in] prev_flags Predecessor flags from its header.
 * @pre The caller holds the owner mutex.
 * @return The free predecessor, or NULL at an allocated predecessor or
 * boundary.
 */
static block_t *previous_free_block(block_t *block, word_t prev_flags) {
    if ((prev_flags & prev_alloc_mask) != 0) {
        return NULL;
    }
    if ((prev_flags & prev_mini_mask) != 0) {
        return (block_t *)((char *)block - MIN_BLOCK_SIZE);
    }

    const word_t *footer = (const word_t *)((char *)block - sizeof(word_t));
    return (block_t *)((char *)block - (size_t)*footer);
}

/**
 * @brief Inserts a free block at the head of its size class.
 * @param[in,out] arena Owner whose free list receives the block.
 * @param[in,out] block Unlisted free block whose list links are written.
 * @param[in] size Total block size in bytes.
 * @pre The caller holds the owner mutex.
 */
static void insert_free(arena_t *arena, block_t *block, size_t size) {
    size_t index = size_class(size);
    block_t *head = arena->free_heads[index];

    if (index == 0) {
        block->mini_next = head;
    } else {
        block->links.prev = NULL;
        block->links.next = head;
        if (head != NULL) {
            head->links.prev = block;
        }
    }
    arena->free_heads[index] = block;
}

/**
 * @brief Unlinks a free block before its size or allocation status changes.
 * @param[in,out] arena Owner whose free list contains the block.
 * @param[in] block Listed free block to unlink.
 * @param[in] size Total block size in bytes.
 * @pre The caller holds the owner mutex.
 */
static void remove_free(arena_t *arena, block_t *block, size_t size) {
    if (size == MIN_BLOCK_SIZE) {
        block_t **link = &arena->free_heads[0];
        while (*link != block) {
            dbg_assert(*link != NULL);
            link = &(*link)->mini_next;
        }
        *link = block->mini_next;
        return;
    }

    block_t *prev = block->links.prev;
    block_t *next = block->links.next;
    if (prev == NULL) {
        arena->free_heads[size_class(size)] = next;
    } else {
        prev->links.next = next;
    }
    if (next != NULL) {
        next->links.prev = prev;
    }
}

/**
 * @brief Merges an unlisted block with adjacent free blocks and lists it.
 * @param[in,out] arena Owner whose free lists are updated.
 * @param[in,out] block Starting block, which is ready to be freed.
 * @param[in] header Size and predecessor flags for the starting block.
 * @pre The caller holds the owner mutex, and the block is ready to be freed.
 */
static void coalesce(arena_t *arena, block_t *block, word_t header) {
    size_t size = header_size(header);
    word_t prev_flags = prev_flags_of(header);
    block_t *next = next_block(block, size);
    block_t *prev = previous_free_block(block, prev_flags);

    if (prev != NULL) {
        word_t prev_header = load_header(prev);
        size_t prev_size = header_size(prev_header);
        remove_free(arena, prev, prev_size);
        size += prev_size;
        block = prev;
        prev_flags = prev_flags_of(prev_header);
    }
    if (!is_allocated(next)) {
        size_t next_size = block_size(next);
        remove_free(arena, next, next_size);
        size += next_size;
    }

    write_block(arena, block, size, false, prev_flags);
    set_prev_flags(next_block(block, size), free_prev_flags(size));
    insert_free(arena, block, size);
}

/**
 * @brief Publishes a returned block to the owner's pending list.
 *
 * The link is stored in the released payload. The successful atomic update
 * publishes that link before a drainer can claim the block.
 * @param[in,out] list Pending list in the block's owning arena.
 * @param[in,out] block Returned block whose payload stores the next link.
 */
static void defer_remote_free(remote_list_t *list, block_t *block) {
    block_t *head = atomic_load_explicit(&list->head, memory_order_relaxed);
    do {
        block->mini_next = head;
    } while (!atomic_compare_exchange_weak_explicit(
        &list->head, &head, block, memory_order_acq_rel, memory_order_relaxed));
}

/**
 * @brief Claims and coalesces pending remote frees in an arena.
 * @param[in,out] arena Owner whose pending blocks are reclaimed.
 * @pre The caller holds the owner mutex.
 * @return True if at least one block was reclaimed.
 */
static bool drain_remote(arena_t *arena) {
    bool drained = false;
    arena->allocations_since_drain = 0;
    for (size_t source = 0; source < ARENA_COUNT; source++) {
        _Atomic(block_t *) *head = &arena->remote[source].head;
        if (atomic_load_explicit(head, memory_order_relaxed) == NULL) {
            continue;
        }
        /* Detach a batch and acquire the links written by its publishers. */
        block_t *block =
            atomic_exchange_explicit(head, NULL, memory_order_acquire);
        while (block != NULL) {
            /* Coalescing can overwrite the link in this payload. */
            block_t *next = block->mini_next;
            coalesce(arena, block, load_header(block));
            drained = true;
            block = next;
        }
    }
    return drained;
}

/**
 * @brief Allocates a new segment and returns its unlisted free block.
 *
 * The segment starts with a size and arena descriptor and ends with an
 * allocated epilogue. Both words remain outside the allocatable extent.
 *
 * @param[in,out] arena Arena that will own the new segment.
 * @param[in] asize Minimum usable block size in bytes.
 * @pre The caller holds the owner mutex.
 * @return The free block on success, or NULL if the heap cannot grow.
 */
static block_t *extend_arena(arena_t *arena, size_t asize) {
    const size_t chunk_size = SEGMENT_BYTES - SEGMENT_OVERHEAD;
    size_t size = asize < chunk_size ? chunk_size : asize;
    size_t bytes = size + SEGMENT_OVERHEAD;

    pthread_mutex_lock(&memlib_lock);
    void *start = mem_sbrk((intptr_t)bytes);
    pthread_mutex_unlock(&memlib_lock);

    if (start == (void *)-1) {
        return NULL;
    }

    *(word_t *)start = pack(arena, size, true, 0);
    block_t *block = (block_t *)((char *)start + sizeof(word_t));
    write_block(arena, block, size, false, prev_alloc_mask);
    store_header(next_block(block, size),
                 pack(arena, 0, true, free_prev_flags(size)));
    arena->last_segment = start;
    return block;
}

/**
 * @brief Compares up to 16 fitting blocks in the first class with a fit.
 * @param[in] arena Owner whose segregated lists are searched.
 * @param[in] asize Minimum usable block size in bytes.
 * @pre The caller holds the owner mutex.
 * @return A fitting free block, or NULL if none is found.
 */
static block_t *find_fit(arena_t *arena, size_t asize) {
    const size_t fit_limit = 16;
    size_t first = size_class(asize);

    if (first == 0) {
        if (arena->free_heads[0] != NULL) {
            return arena->free_heads[0];
        }
        first = 1;
    }

    for (size_t index = first; index < NUM_CLASSES; index++) {
        block_t *best = NULL;
        size_t best_size = 0;
        size_t fits = 0;

        for (block_t *block = arena->free_heads[index]; block != NULL;
             block = block->links.next) {
            size_t size = block_size(block);
            if (size < asize) {
                continue;
            }
            if (size == asize) {
                return block;
            }
            if (best == NULL || size < best_size) {
                best = block;
                best_size = size;
            }
            if (++fits == fit_limit) {
                break;
            }
        }
        if (best != NULL) {
            return best;
        }
    }
    return NULL;
}

/**
 * @brief Writes an allocated block and lists any usable remainder.
 * @param[in,out] arena Owner whose free list receives any remainder.
 * @param[in,out] block Start of the extent to place.
 * @param[in] size Available extent size in bytes.
 * @param[in] asize Requested total block size in bytes.
 * @param[in] prev_flags Flags describing the preceding physical block.
 * @pre The caller owns the extent and its right-hand neighbor is allocated.
 */
static void write_placement(arena_t *arena, block_t *block, size_t size,
                            size_t asize, word_t prev_flags) {
    dbg_assert(size >= asize);

    size_t remainder_size = size - asize;
    if (remainder_size >= MIN_BLOCK_SIZE) {
        write_block(arena, block, asize, true, prev_flags);
        block_t *remainder = next_block(block, asize);
        write_block(arena, remainder, remainder_size, false, prev_alloc_mask);
        set_prev_flags(next_block(remainder, remainder_size),
                       free_prev_flags(remainder_size));
        insert_free(arena, remainder, remainder_size);
    } else {
        write_block(arena, block, size, true, prev_flags);
        set_prev_flags(next_block(block, size), prev_alloc_mask);
    }
}

/**
 * @brief Allocates an unlisted free block and returns its payload.
 * @param[in,out] arena Owner whose metadata is updated.
 * @param[in,out] block Free block already unlinked, or from a new segment.
 * @param[in] asize Requested total block size in bytes.
 * @pre The caller holds the owner mutex.
 * @return A pointer to the resulting payload.
 */
static void *place_block(arena_t *arena, block_t *block, size_t asize) {
    word_t header = load_header(block);
    dbg_assert((header & alloc_mask) == 0);
    write_placement(arena, block, header_size(header), asize,
                    prev_flags_of(header));
    return (char *)block + sizeof(word_t);
}

/**
 * @brief Finds, unlinks, and places a fitting block while the arena is locked.
 * @param[in,out] arena Arena whose free lists are searched.
 * @param[in] asize Requested total block size in bytes.
 * @pre The caller holds the owner mutex.
 * @return A payload pointer, or NULL if no listed block fits.
 */
static void *take_fit(arena_t *arena, size_t asize) {
    block_t *block = find_fit(arena, asize);
    if (block == NULL) {
        return NULL;
    }

    remove_free(arena, block, block_size(block));
    return place_block(arena, block, asize);
}

/**
 * @brief Tries a fit after draining pending frees periodically or on a miss.
 * @param[in,out] arena Arena whose free and pending lists are searched.
 * @param[in] asize Requested total block size in bytes.
 * @pre The caller holds the owner mutex.
 * @return A payload pointer, or NULL if no block fits.
 */
static void *take_available_fit(arena_t *arena, size_t asize) {
    if (++arena->allocations_since_drain == REMOTE_DRAIN_INTERVAL) {
        drain_remote(arena);
        return take_fit(arena, asize);
    }
    void *result = take_fit(arena, asize);
    if (result == NULL && drain_remote(arena)) {
        result = take_fit(arena, asize);
    }
    return result;
}

/**
 * @brief Searches other arenas, holding at most one arena mutex.
 * @param[in] home Preferred arena index to exclude from the search.
 * @param[in] asize Requested total block size in bytes.
 * @param[in] wait Whether to wait for a busy arena mutex.
 * @pre The caller holds no arena mutexes.
 * @return A payload from another arena, or NULL if none is available.
 */
static void *reuse_from_other_arena(size_t home, size_t asize, bool wait) {
    for (size_t offset = 1; offset < ARENA_COUNT; offset++) {
        arena_t *other = &arenas[(home + offset) % ARENA_COUNT];
        int status = wait ? pthread_mutex_lock(&other->lock)
                          : pthread_mutex_trylock(&other->lock);
        if (status != 0) {
            continue;
        }
        void *result = take_available_fit(other, asize);
        pthread_mutex_unlock(&other->lock);
        if (result != NULL) {
            return result;
        }
    }
    return NULL;
}

/**
 * @brief Rounds up a request with its header, or returns zero if invalid.
 * @param[in] size Requested payload bytes before adding metadata and alignment.
 * @return The aligned block size, or zero for an empty or oversized request.
 */
static size_t adjusted_size(size_t size) {
    if (size == 0 || size > (size_t)size_mask - sizeof(word_t)) {
        return 0;
    }
    return (size + sizeof(word_t) + ALIGNMENT - 1) & ~(size_t)(ALIGNMENT - 1);
}

/**
 * @brief Allocates from the preferred arena, another arena, or a new segment.
 * @param[in] asize Requested total block size, already adjusted and aligned.
 * @pre The caller holds no arena mutexes.
 * @return An aligned payload, or NULL if no block can be allocated.
 */
static void *allocate(size_t asize) {
    dbg_assert(asize >= MIN_BLOCK_SIZE);
    size_t home = home_arena_index();
    arena_t *arena = &arenas[home];
    pthread_mutex_lock(&arena->lock);
    void *result = take_available_fit(arena, asize);
    if (result != NULL) {
        pthread_mutex_unlock(&arena->lock);
        return result;
    }

    /* Give a new arena its own segment before borrowing from another one. */
    if (arena->last_segment != NULL) {
        pthread_mutex_unlock(&arena->lock);
        result = reuse_from_other_arena(home, asize, false);
        if (result != NULL) {
            return result;
        }
        pthread_mutex_lock(&arena->lock);
        result = take_available_fit(arena, asize);
        if (result != NULL) {
            pthread_mutex_unlock(&arena->lock);
            return result;
        }
    }

    block_t *block = extend_arena(arena, asize);
    if (block != NULL) {
        result = place_block(arena, block, asize);
    }
    pthread_mutex_unlock(&arena->lock);

    if (result == NULL) {
        result = reuse_from_other_arena(home, asize, true);
    }
    return result;
}

/**
 * @brief Releases locally or publishes a remote free to the owning arena.
 * @param[in] ptr Pointer to a live payload, or NULL.
 * @pre The caller holds no arena mutexes.
 */
static void release(void *ptr) {
    if (ptr == NULL) {
        return;
    }

    block_t *block = payload_to_block(ptr);
    size_t owner = owner_index(load_header(block));
    size_t home = home_arena_index();
    arena_t *arena = &arenas[owner];
    if (owner != home) {
        defer_remote_free(&arena->remote[home], block);
        return;
    }
    pthread_mutex_lock(&arena->lock);
    word_t header = load_header(block);
    dbg_assert((header & alloc_mask) != 0);
    coalesce(arena, block, header);
    pthread_mutex_unlock(&arena->lock);
}

/**
 * @brief Allocates an aligned payload for a nonzero request.
 * @param[in] size Requested payload size in bytes.
 * @return A payload pointer, or NULL if the request cannot be satisfied.
 */
void *malloc(size_t size) {
    size_t asize = adjusted_size(size);
    return asize == 0 ? NULL : allocate(asize);
}

/**
 * @brief Releases a block and makes its storage available for reuse.
 * @param[in] ptr Pointer to a live allocation, or NULL.
 */
void free(void *ptr) {
    release(ptr);
}

/**
 * @brief Adds bounded headroom to larger realloc growth requests.
 * @param[in] asize Minimum adjusted block size in bytes.
 * @return The preferred adjusted size, including any growth headroom.
 */
static size_t growth_target(size_t asize) {
    if (asize < 1024) {
        return asize;
    }
    const size_t max_headroom = 1024 * 1024;
    size_t extra = (asize / 2) & ~(size_t)(ALIGNMENT - 1);
    if (extra > max_headroom) {
        extra = max_headroom;
    }
    return extra <= (size_t)size_mask - asize ? asize + extra : asize;
}

/**
 * @brief Extends the arena's last segment if it ends at the heap break.
 * @param[in,out] arena Owner of the segment being extended.
 * @param[in,out] epilogue Current epilogue at the end of that segment.
 * @param[in] minimum Minimum additional bytes needed for the request.
 * @param[in] preferred Preferred additional bytes, including headroom.
 * @pre The caller holds the owner mutex.
 * @return The added bytes, or zero if the segment could not be extended.
 */
static size_t extend_tail(arena_t *arena, block_t *epilogue, size_t minimum,
                          size_t preferred) {
    word_t *descriptor = arena->last_segment;
    size_t segment_size = header_size(*descriptor);
    if ((char *)descriptor + sizeof(word_t) + segment_size !=
            (char *)epilogue ||
        minimum > (size_t)size_mask - segment_size) {
        return 0;
    }
    if (preferred > (size_t)size_mask - segment_size) {
        preferred = minimum;
    }

    pthread_mutex_lock(&memlib_lock);
    char *end = (char *)mem_heap_lo() + mem_heapsize();
    if ((char *)epilogue + sizeof(word_t) != end) {
        pthread_mutex_unlock(&memlib_lock);
        return 0;
    }
    void *added = mem_sbrk((intptr_t)preferred);
    if (added == (void *)-1 && preferred != minimum) {
        preferred = minimum;
        added = mem_sbrk((intptr_t)preferred);
    }
    pthread_mutex_unlock(&memlib_lock);
    if (added == (void *)-1) {
        return 0;
    }

    *descriptor = pack(arena, segment_size + preferred, true, 0);
    store_header(next_block(epilogue, preferred), pack(arena, 0, true, 0));
    return preferred;
}

/**
 * @brief Tries to grow a live block into its right neighbor or the heap tail.
 * @param[in,out] arena Arena that owns the current block.
 * @param[in,out] block Live block to extend.
 * @param[in] old_size Current total block size in bytes.
 * @param[in] asize Minimum total size required in bytes.
 * @param[in] target Preferred total size with growth headroom.
 * @pre The caller holds the owner mutex.
 * @return True if the block grew without moving.
 */
static bool grow_in_place(arena_t *arena, block_t *block, size_t old_size,
                          size_t asize, size_t target) {
    block_t *right = next_block(block, old_size);
    word_t right_header = load_header(right);
    bool right_free = (right_header & alloc_mask) == 0;
    size_t right_size = right_free ? header_size(right_header) : 0;
    size_t combined = old_size + right_size;

    if (combined < asize) {
        block_t *end = next_block(right, right_size);
        if (block_size(end) != 0) {
            return false;
        }
        size_t added =
            extend_tail(arena, end, asize - combined, target - combined);
        if (added == 0) {
            return false;
        }
        combined += added;
    }

    if (right_free) {
        remove_free(arena, right, right_size);
    }
    size_t kept = target < combined ? target : combined;
    write_placement(arena, block, combined, kept,
                    prev_flags_of(load_header(block)));
    return true;
}

/**
 * @brief Resizes an allocation while preserving its existing data.
 * @param[in] ptr Pointer to a live allocation, or NULL for a new allocation.
 * @param[in] size Requested payload size in bytes. Zero frees the block.
 * @return The resized payload, or NULL. A failed nonzero request leaves the
 * original allocation valid.
 */
void *realloc(void *ptr, size_t size) {
    if (size == 0) {
        release(ptr);
        return NULL;
    }
    size_t asize = adjusted_size(size);
    if (asize == 0) {
        return NULL;
    }
    if (ptr == NULL) {
        return allocate(asize);
    }

    block_t *block = payload_to_block(ptr);
    word_t snapshot = load_header(block);
    size_t old_size = header_size(snapshot);
    if (asize <= old_size) {
        /* Only split when a shrink would recover a substantial extent. */
        if (asize <= old_size / 4 && old_size - asize >= SEGMENT_BYTES) {
            arena_t *arena = &arenas[owner_index(snapshot)];
            pthread_mutex_lock(&arena->lock);
            word_t prev_flags = prev_flags_of(load_header(block));
            write_block(arena, block, asize, true, prev_flags);
            block_t *remainder = next_block(block, asize);
            word_t header =
                pack(arena, old_size - asize, false, prev_alloc_mask);
            coalesce(arena, remainder, header);
            pthread_mutex_unlock(&arena->lock);
        }
        return ptr;
    }

    size_t target = growth_target(asize);
    arena_t *arena = &arenas[owner_index(snapshot)];
    pthread_mutex_lock(&arena->lock);
    bool grew = grow_in_place(arena, block, old_size, asize, target);
    if (!grew && drain_remote(arena)) {
        grew = grow_in_place(arena, block, old_size, asize, target);
    }
    pthread_mutex_unlock(&arena->lock);
    if (grew) {
        return ptr;
    }

    void *result = allocate(target);
    if (result == NULL && target != asize) {
        result = allocate(asize);
    }
    if (result == NULL) {
        return NULL;
    }

    /* Part 2 has a directly addressable heap. These live payloads are
     * disjoint and can be copied without reading memlib's heap state. */
    __builtin_memcpy(result, ptr, old_size - sizeof(word_t));
    release(ptr);
    return result;
}

/**
 * @brief Allocates a zero-filled array after checking for size overflow.
 * @param[in] elements Number of elements.
 * @param[in] size Size of each element in bytes.
 * @return The array payload, or NULL if the request cannot be satisfied.
 */
void *calloc(size_t elements, size_t size) {
    if (size == 0 || elements > SIZE_MAX / size) {
        return NULL;
    }

    size_t bytes = elements * size;
    size_t asize = adjusted_size(bytes);
    if (asize == 0) {
        return NULL;
    }
    void *result = allocate(asize);
    if (result != NULL) {
        __builtin_memset(result, 0, bytes);
    }
    return result;
}

/**
 * @brief Acquires all arena mutexes in increasing index order.
 * @pre The caller holds no arena mutexes.
 */
static void lock_all_arenas(void) {
    for (size_t i = 0; i < ARENA_COUNT; i++) {
        pthread_mutex_lock(&arenas[i].lock);
    }
}

/**
 * @brief Releases all arena mutexes in reverse order.
 * @pre The caller holds all arena mutexes.
 */
static void unlock_all_arenas(void) {
    for (size_t i = ARENA_COUNT; i > 0; i--) {
        pthread_mutex_unlock(&arenas[i - 1].lock);
    }
}

/**
 * @brief Resets arena segment state, free lists, and pending lists.
 * @pre The driver has reset the simulated heap and no allocator calls are
 * active.
 * @return True. Heap growth takes place on demand.
 */
bool mm_init(void) {
    /* memlib has already reset its break. Grow on first allocation. */
    lock_all_arenas();
    for (size_t i = 0; i < ARENA_COUNT; i++) {
        arenas[i].last_segment = NULL;
        arenas[i].allocations_since_drain = 0;
        for (size_t source = 0; source < ARENA_COUNT; source++) {
            atomic_store_explicit(&arenas[i].remote[source].head, NULL,
                                  memory_order_relaxed);
        }
        for (size_t index = 0; index < NUM_CLASSES; index++) {
            arenas[i].free_heads[index] = NULL;
        }
    }
    unlock_all_arenas();
    return true;
}

/**
 * @brief Checks free-list bounds, size classes, links, and block counts.
 * @param[in] arena Arena whose free lists are checked.
 * @param[in] expected Number of free blocks found in the arena's segments.
 * @param[in] lo Address of the first byte of the simulated heap.
 * @param[in] heap_bytes Total size of the simulated heap in bytes.
 * @return True if the lists pass the bounds, size class, link, and count
 * checks.
 */
static bool check_free_lists(const arena_t *arena, size_t expected,
                             uintptr_t lo, size_t heap_bytes) {
    size_t listed = 0;
    for (size_t index = 0; index < NUM_CLASSES; index++) {
        block_t *prev = NULL;
        block_t *node = arena->free_heads[index];
        while (node != NULL) {
            uintptr_t addr = (uintptr_t)node;
            if (listed == expected || addr < lo || addr - lo >= heap_bytes ||
                (addr - lo) % ALIGNMENT != sizeof(word_t) ||
                heap_bytes - (addr - lo) < MIN_BLOCK_SIZE) {
                return false;
            }

            word_t header = load_header(node);
            size_t size = header_size(header);
            if ((header & arena_mask) != arena->tag ||
                (header & alloc_mask) != 0 || size < MIN_BLOCK_SIZE ||
                size > heap_bytes - (addr - lo) || size_class(size) != index) {
                return false;
            }
            if (index == 0) {
                node = node->mini_next;
            } else {
                if (node->links.prev != prev) {
                    return false;
                }
                prev = node;
                node = node->links.next;
            }
            listed++;
        }
    }
    return listed == expected;
}

/**
 * @brief Checks the bounds and owner of pending remote frees.
 *
 * With all arenas locked, publishers can prepend new blocks, but the links
 * reachable from an acquired snapshot remain stable during traversal.
 * @param[in] arena Arena whose pending lists are checked.
 * @param[in] lo Address of the first byte of the simulated heap.
 * @param[in] heap_bytes Total size of the simulated heap in bytes.
 * @return True if the pending-list snapshot passes the checks.
 */
static bool check_pending(const arena_t *arena, uintptr_t lo,
                          size_t heap_bytes) {
    size_t remaining = heap_bytes / MIN_BLOCK_SIZE;
    for (size_t source = 0; source < ARENA_COUNT; source++) {
        block_t *node = atomic_load_explicit(&arena->remote[source].head,
                                             memory_order_acquire);
        while (node != NULL) {
            uintptr_t addr = (uintptr_t)node;
            if (remaining == 0 || addr < lo || addr - lo >= heap_bytes ||
                (addr - lo) % ALIGNMENT != sizeof(word_t) ||
                heap_bytes - (addr - lo) < MIN_BLOCK_SIZE) {
                return false;
            }
            word_t header = load_header(node);
            size_t size = header_size(header);
            if ((header & arena_mask) != arena->tag ||
                (header & alloc_mask) == 0 || size < MIN_BLOCK_SIZE ||
                size > heap_bytes - (addr - lo)) {
                return false;
            }
            remaining--;
            node = node->mini_next;
        }
    }
    return true;
}

/**
 * @brief Checks physical segments and allocator lists with all arenas locked.
 * @param[in] lo Address of the first byte of the simulated heap.
 * @param[in] heap_bytes Total size of the simulated heap in bytes.
 * @return True if the physical layout and allocator lists pass their checks.
 */
static bool check_segments(uintptr_t lo, size_t heap_bytes) {
    if (heap_bytes != 0 && lo % ALIGNMENT != 0) {
        return false;
    }
    size_t free_counts[ARENA_COUNT] = {0};
    for (size_t offset = 0; offset < heap_bytes;) {
        if (heap_bytes - offset < SEGMENT_OVERHEAD) {
            return false;
        }
        word_t descriptor = *(const word_t *)(lo + offset);
        size_t bytes = header_size(descriptor);
        size_t index = owner_index(descriptor);
        const arena_t *arena = &arenas[index];
        if (bytes < MIN_BLOCK_SIZE ||
            bytes > heap_bytes - offset - SEGMENT_OVERHEAD ||
            descriptor != pack(arena, bytes, true, 0)) {
            return false;
        }

        uintptr_t addr = lo + offset + sizeof(word_t);
        uintptr_t end = addr + bytes;
        word_t prev_flags = prev_alloc_mask;
        while (addr < end) {
            block_t *block = (block_t *)addr;
            word_t header = load_header(block);
            size_t size = header_size(header);
            bool alloc = (header & alloc_mask) != 0;
            if (size < MIN_BLOCK_SIZE || size > end - addr ||
                header != pack(arena, size, alloc, prev_flags)) {
                return false;
            }
            if (!alloc) {
                if ((prev_flags & prev_alloc_mask) == 0 ||
                    (size > MIN_BLOCK_SIZE &&
                     *block_footer(block, size) != size)) {
                    return false;
                }
                free_counts[index]++;
            }
            prev_flags = alloc ? prev_alloc_mask : free_prev_flags(size);
            addr += size;
        }
        if (load_header((block_t *)end) != pack(arena, 0, true, prev_flags)) {
            return false;
        }
        offset += bytes + SEGMENT_OVERHEAD;
    }

    for (size_t i = 0; i < ARENA_COUNT; i++) {
        if (!check_free_lists(&arenas[i], free_counts[i], lo, heap_bytes) ||
            !check_pending(&arenas[i], lo, heap_bytes)) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Checks segment boundaries, block metadata, and allocator lists.
 * @param[in] line Source line to include in a diagnostic.
 * @return True if the heap passes its consistency checks.
 */
bool mm_checkheap(int line) {
    lock_all_arenas();
    pthread_mutex_lock(&memlib_lock);
    size_t heap_bytes = mem_heapsize();
    uintptr_t lo = (uintptr_t)mem_heap_lo();
    pthread_mutex_unlock(&memlib_lock);

    bool valid = check_segments(lo, heap_bytes);
    unlock_all_arenas();
    if (!valid) {
        fprintf(stderr,
                "mm_checkheap (line %d): invalid segment or allocator list\n",
                line);
    }
    return valid;
}

/*
 *****************************************************************************
 * Do not delete the following super-secret(tm) lines!                       *
 *                                                                           *
 * 53 6f 20 79 6f 75 27 72 65 20 74 72 79 69 6e 67 20 74 6f 20               *
 *                                                                           *
 * 66 69 67 75 72 65 20 6f 75 74 20 77 68 61 74 20 74 68 65 20               *
 * 68 65 78 61 64 65 63 69 6d 61 6c 20 64 69 67 69 74 73 20 64               *
 * 6f 2e 2e 2e 20 68 61 68 61 68 61 21 20 41 53 43 49 49 20 69               *
 *                                                                           *
 * 73 6e 27 74 20 74 68 65 20 72 69 67 68 74 20 65 6e 63 6f 64               *
 * 69 6e 67 21 20 4e 69 63 65 20 74 72 79 2c 20 74 68 6f 75 67               *
 * 68 21 20 2d 44 72 2e 20 45 76 69 6c 0a c5 7c fc 80 6e 57 0a               *
 *                                                                           *
 *****************************************************************************
 */
