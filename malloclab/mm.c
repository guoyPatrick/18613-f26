/**
 * @file mm.c
 * @brief A 64-bit sequential allocator with segregated free lists
 *
 * 15-213: Introduction to Computer Systems
 *
 * Block sizes are multiples of 16 bytes, and payloads are 16-byte aligned.
 * A header stores the block size and allocation status along with flags
 * describing its physical predecessor. Ordinary free blocks use a size-only
 * footer and two free-list links. The 16-byte mini blocks use one free-list
 * link and locate a free mini predecessor by its fixed size.
 *
 * Allocation searches the segregated lists for a fit, extends the heap on
 * a miss, and splits a block when the remainder can form a valid free block.
 * Freeing a block coalesces it with any free physical neighbors before
 * inserting the combined block into the appropriate size class.
 *
 *************************************************************************
 *
 * ADVICE FOR STUDENTS.
 * - Step 0: Please read the writeup!
 * - Step 1: Write your heap checker.
 * - Step 2: Write contracts / debugging assert statements.
 * - Good luck, and have fun!
 *
 *************************************************************************
 *
 * @author Guo Yu <guoy@andrew.cmu.edu>
 */

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "memlib.h"
#include "mm.h"

/* Do not change the following! */

#ifdef DRIVER
/* create aliases for driver tests */
#define malloc mm_malloc
#define free mm_free
#define realloc mm_realloc
#define calloc mm_calloc
#define memset mem_memset
#define memcpy mem_memcpy
#endif /* def DRIVER */

/* You can change anything from here onward */

/*
 *****************************************************************************
 * If DEBUG is defined (such as when running mdriver-dbg), these macros      *
 * are enabled. You can use them to print debugging output and to check      *
 * contracts only in debug mode.                                             *
 *                                                                           *
 * Only debugging macros with names beginning "dbg_" are allowed.            *
 * You may not define any other macros having arguments.                     *
 *****************************************************************************
 */
#ifdef DEBUG
/* When DEBUG is defined, these form aliases to useful functions */
#define dbg_requires(expr) assert(expr)
#define dbg_assert(expr) assert(expr)
#define dbg_ensures(expr) assert(expr)
#define dbg_printf(...) ((void)printf(__VA_ARGS__))
#define dbg_printheap(...) print_heap(__VA_ARGS__)
#else
/* When DEBUG is not defined, these should emit no code whatsoever,
 * not even from evaluation of argument expressions.  However,
 * argument expressions should still be syntax-checked and should
 * count as uses of any variables involved.  This used to use a
 * straightforward hack involving sizeof(), but that can sometimes
 * provoke warnings about misuse of sizeof().  I _hope_ that this
 * newer, less straightforward hack will be more robust.
 * Hat tip to Stack Overflow poster chqrlie (see
 * https://stackoverflow.com/questions/72647780).
 */
#define dbg_discard_expr_(...) ((void)((0) && printf(__VA_ARGS__)))
#define dbg_requires(expr) dbg_discard_expr_("%d", !(expr))
#define dbg_assert(expr) dbg_discard_expr_("%d", !(expr))
#define dbg_ensures(expr) dbg_discard_expr_("%d", !(expr))
#define dbg_printf(...) dbg_discard_expr_(__VA_ARGS__)
#define dbg_printheap(...) ((void)((0) && print_heap(__VA_ARGS__)))
#endif

/* Basic constants */

typedef uint64_t word_t;

/** @brief Word and header size (bytes) */
static const size_t wsize = sizeof(word_t);

/** @brief Double word size (bytes) */
static const size_t dsize = 2 * wsize;

/** @brief Minimum block size (bytes) */
static const size_t min_block_size = dsize;

/** @brief Default heap extension size in bytes, a multiple of dsize. */
static const size_t chunksize = (1 << 12);

/** @brief Selects the current block's allocation bit. */
static const word_t alloc_mask = 0x1;

/** @brief Marks an allocated physical predecessor. */
static const word_t prev_alloc_mask = 0x2;
/** @brief Marks a free 16-byte physical predecessor. */
static const word_t prev_mini_mask = 0x4;

/** @brief Selects the size field while clearing the low four flag bits. */
static const word_t size_mask = ~(word_t)0xF;

/** @brief Block header followed by the payload or free-list links. */
typedef struct block {
    /** @brief Block size, allocation bit, and predecessor flags. */
    word_t header;

    /** @brief Payload storage shared with free-list links. */
    union {
        char payload[0];
        /** @brief Next link in the singly linked mini-block list. */
        struct block *mini_next;
        /** @brief Doubly linked list pointers for ordinary free blocks. */
        struct {
            struct block *prev;
            struct block *next;
        } links;
    };

    /* The footer of an ordinary free block is at its size-dependent end. */
} block_t;

/* Global variables */

/** @brief Pointer to first block in the heap */
static block_t *heap_start = NULL;
/** @brief Inclusive size limits for all but the largest class. */
static const size_t class_limits[] = {
    16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096, 8192,
};
enum { NUM_CLASSES = sizeof(class_limits) / sizeof(class_limits[0]) + 1 };
/** @brief Segregated list heads, including the mini-block list at index zero.
 */
static block_t *free_heads[NUM_CLASSES];

/**
 * @brief Maps a block size to its segregated list.
 * @param[in] size Total block size in bytes.
 * @return The matching class index, including the unbounded final class.
 */
static size_t size_class(size_t size) {
    size_t index = 0;
    while (index < NUM_CLASSES - 1 && size > class_limits[index]) {
        index++;
    }
    return index;
}

/*
 *****************************************************************************
 * The functions below are short wrapper functions to perform                *
 * bit manipulation, pointer arithmetic, and other helper operations.        *
 *                                                                           *
 * We've given you the function header comments for the functions below      *
 * to help you understand how this baseline code works.                      *
 *                                                                           *
 * Note that these function header comments are short since the functions    *
 * they are describing are short as well; you will need to provide           *
 * adequate details for the functions that you write yourself!               *
 *****************************************************************************
 */

/*
 * ---------------------------------------------------------------------------
 *                        BEGIN SHORT HELPER FUNCTIONS
 * ---------------------------------------------------------------------------
 */

/**
 * @brief Returns the larger of two sizes.
 * @param[in] x First size.
 * @param[in] y Second size.
 * @return The larger value.
 */
static size_t max(size_t x, size_t y) {
    return (x > y) ? x : y;
}

/**
 * @brief Rounds a size up to a multiple of the given alignment.
 * @param[in] size Size to round up in bytes.
 * @param[in] n Nonzero alignment in bytes.
 * @pre Adding n - 1 to size is representable as size_t.
 * @return The rounded size in bytes.
 */
static size_t round_up(size_t size, size_t n) {
    return n * ((size + (n - 1)) / n);
}

/**
 * @brief Combines a block size and allocation flags into a header word.
 * @param[in] size Aligned block size in bytes, or zero for a boundary tag.
 * @param[in] alloc Whether the current block is marked allocated.
 * @param[in] prev_flags Flags that describe the physical predecessor.
 * @return The packed header word.
 */
static word_t pack(size_t size, bool alloc, word_t prev_flags) {
    return (word_t)size | prev_flags | (alloc ? alloc_mask : 0);
}

/**
 * @brief Reads the size field from a block header or footer.
 * @param[in] word Packed header or size-only footer.
 * @return The size in bytes after clearing the low flag bits.
 */
static size_t extract_size(word_t word) {
    return (word & size_mask);
}

/**
 * @brief Returns the total size stored in a block header.
 * @param[in] block Block whose header is read.
 * @return The block size in bytes, or zero for an epilogue.
 */
static size_t get_size(block_t *block) {
    return extract_size(block->header);
}

/**
 * @brief Locates a block header from the start of its payload.
 * @param[in] bp Address immediately following the header.
 * @return A pointer to the corresponding block header.
 */
static block_t *payload_to_header(void *bp) {
    return (block_t *)((char *)bp - offsetof(block_t, payload));
}

/**
 * @brief Locates the payload directly after a block header.
 * @param[in] block Block whose payload address is requested.
 * @pre The block has a nonzero size.
 * @return A pointer to the start of the payload.
 */
static void *header_to_payload(block_t *block) {
    dbg_requires(get_size(block) != 0);
    return (void *)(block->payload);
}

/**
 * @brief Locates the last word of an ordinary free block.
 * @param[in] block Free block larger than the mini-block size.
 * @return A pointer to its size-only footer.
 */
static word_t *header_to_footer(block_t *block) {
    dbg_requires(get_size(block) > min_block_size);
    return (word_t *)((char *)block + get_size(block) - wsize);
}

/**
 * @brief Locates a free block's header from its size-only footer.
 * @param[in] footer Footer of an ordinary free block with nonzero size.
 * @return A pointer to the start of that block.
 */
static block_t *footer_to_header(word_t *footer) {
    size_t size = extract_size(*footer);
    dbg_assert(size != 0 && "Called footer_to_header on the prologue block");
    return (block_t *)((char *)footer + wsize - size);
}

/**
 * @brief Returns the payload capacity of an allocated block.
 * @param[in] block Allocated block whose capacity is requested.
 * @return The total block size minus the header size, in bytes.
 */
static size_t get_payload_size(block_t *block) {
    dbg_requires((block->header & alloc_mask) != 0);
    return get_size(block) - wsize;
}

/**
 * @brief Reads the allocation bit from a header word.
 * @param[in] word Packed header word.
 * @return True if the allocation bit is set.
 */
static bool extract_alloc(word_t word) {
    return (bool)(word & alloc_mask);
}

/**
 * @brief Tests the allocation bit of a block or epilogue.
 * @param[in] block Block whose header is read.
 * @return True if the header marks the block allocated.
 */
static bool get_alloc(block_t *block) {
    return extract_alloc(block->header);
}

/**
 * @brief Reads the predecessor flags from a block header.
 * @param[in] block Block whose header is read.
 * @return The previous-allocation and previous-mini bits.
 */
static word_t get_prev_flags(block_t *block) {
    return block->header & (prev_alloc_mask | prev_mini_mask);
}

/**
 * @brief Replaces the predecessor flags in a header.
 * @param[in,out] block Block or epilogue whose header is updated.
 * @param[in] prev_flags New predecessor flags.
 */
static void set_prev_flags(block_t *block, word_t prev_flags) {
    block->header &= ~(prev_alloc_mask | prev_mini_mask);
    block->header |= prev_flags;
}

/**
 * @brief Encodes how a free block is described in its successor.
 * @param[in] size Total size of the free block in bytes.
 * @return The mini predecessor bit for a mini block, or zero otherwise.
 */
static word_t free_prev_flags(size_t size) {
    return size == min_block_size ? prev_mini_mask : 0;
}

/**
 * @brief Writes the allocated zero-size header marking the end of the heap.
 * @param[out] block Address of the epilogue header.
 * @param[in] prev_flags Flags describing the last physical block.
 * @pre The header location is the final word of the heap.
 */
static void write_epilogue(block_t *block, word_t prev_flags) {
    dbg_requires((char *)block == (char *)mem_heap_hi() - (wsize - 1));
    block->header = pack(0, true, prev_flags);
}

/**
 * @brief Writes the block header and the footer of an ordinary free block.
 * @param[out] block Address where the block metadata is written.
 * @param[in] size Total aligned block size in bytes.
 * @param[in] alloc Whether to mark the block allocated.
 * @param[in] prev_flags Flags describing the physical predecessor.
 * @pre The block address is valid and size is at least the minimum block size.
 */
static void write_block(block_t *block, size_t size, bool alloc,
                        word_t prev_flags) {
    dbg_requires(block != NULL && size >= min_block_size);
    block->header = pack(size, alloc, prev_flags);
    if (!alloc && size > min_block_size) {
        *header_to_footer(block) = size;
    }
}

/**
 * @brief Finds the next physical block in the heap.
 * @param[in] block Current block.
 * @pre The current block has a nonzero size.
 * @return The next block header, which may be the epilogue.
 */
static block_t *find_next(block_t *block) {
    dbg_requires(block != NULL);
    dbg_requires(get_size(block) != 0 &&
                 "Called find_next on the last block in the heap");
    return (block_t *)((char *)block + get_size(block));
}

/**
 * @brief Locates the footer directly before a block header.
 * @param[in] block Block whose physical predecessor is free and non-mini.
 * @return A pointer to the predecessor's footer.
 */
static word_t *find_prev_footer(block_t *block) {
    dbg_requires(get_prev_flags(block) == 0);
    return (word_t *)((char *)block - wsize);
}

/**
 * @brief Finds the preceding free physical block.
 *
 * A free mini predecessor is located using its fixed size. For an ordinary
 * free predecessor, the footer supplies its size.
 *
 * @param[in] block Current block.
 * @return The previous free block, or NULL when the predecessor is allocated.
 */
static block_t *find_prev(block_t *block) {
    dbg_requires(block != NULL);

    word_t flags = get_prev_flags(block);
    if ((flags & prev_alloc_mask) != 0) {
        return NULL;
    }
    if ((flags & prev_mini_mask) != 0) {
        return (block_t *)((char *)block - min_block_size);
    }
    return footer_to_header(find_prev_footer(block));
}

/*
 * ---------------------------------------------------------------------------
 *                        END SHORT HELPER FUNCTIONS
 * ---------------------------------------------------------------------------
 */

/**
 * @brief Inserts a free block at the head of its segregated list.
 * @param[in,out] block Unlisted free block whose links are initialized.
 */
static void insert_free(block_t *block) {
    dbg_requires(!get_alloc(block));

    size_t index = size_class(get_size(block));
    block_t *head = free_heads[index];
    if (index == 0) {
        block->mini_next = head;
        free_heads[0] = block;
        return;
    }

    block->links.prev = NULL;
    block->links.next = head;
    if (head != NULL) {
        head->links.prev = block;
    }
    free_heads[index] = block;
}

/**
 * @brief Unlinks a free block from its segregated list.
 *
 * Mini blocks have a singly linked list. Ordinary blocks carry both links.
 *
 * @param[in] block Free block currently on its size-class list.
 */
static void remove_free(block_t *block) {
    dbg_requires(!get_alloc(block));
    if (get_size(block) == min_block_size) {
        block_t *head = free_heads[0];

        if (head == block) {
            free_heads[0] = block->mini_next;
        } else {
            block_t *prev = head;
            dbg_assert(prev != NULL);

            while (prev->mini_next != block) {
                prev = prev->mini_next;
                dbg_assert(prev != NULL);
            }

            prev->mini_next = block->mini_next;
        }
        return;
    }
    block_t *prev = block->links.prev;
    block_t *next = block->links.next;

    if (prev == NULL) {
        size_t index = size_class(get_size(block));
        free_heads[index] = next;
    } else {
        prev->links.next = next;
    }

    if (next != NULL) {
        next->links.prev = prev;
    }
}

/**
 * @brief Merges a free block with free physical neighbors and lists the result.
 * @param[in,out] block Free block that has yet to be added to a free list.
 * @return The header of the resulting free block.
 */
static block_t *coalesce_block(block_t *block) {
    /* Find both physical neighbors before rewriting the combined header. */
    dbg_requires(block != NULL && !get_alloc(block));

    block_t *prev = find_prev(block);
    block_t *next = find_next(block);
    size_t size = get_size(block);

    if (prev != NULL) {
        remove_free(prev);
        size += get_size(prev);
        block = prev;
    }

    if (!get_alloc(next)) {
        remove_free(next);
        size += get_size(next);
    }

    write_block(block, size, false, get_prev_flags(block));
    set_prev_flags(find_next(block), free_prev_flags(size));
    insert_free(block);
    return block;
}

/**
 * @brief Extends the heap and installs a new epilogue.
 * @param[in] size Aligned number of bytes to add to the heap.
 * @return The resulting coalesced free block, or NULL if growth fails.
 */
static block_t *extend_heap(size_t size) {
    dbg_requires(size >= min_block_size && size % dsize == 0);
    if (size > (size_t)INTPTR_MAX) {
        return NULL;
    }

    void *bp = mem_sbrk((intptr_t)size);
    if (bp == (void *)-1) {
        return NULL;
    }

    block_t *block = payload_to_header(bp);
    write_block(block, size, false, get_prev_flags(block));
    write_epilogue(find_next(block), free_prev_flags(size));
    return coalesce_block(block);
}

/**
 * @brief Allocates a block and puts any usable remainder on a free list.
 * @param[in,out] block Unlinked free block large enough for the request.
 * @param[in] asize Adjusted total block size in bytes.
 */
static void place_block(block_t *block, size_t asize) {
    size_t size = get_size(block);
    dbg_requires(!get_alloc(block) && asize <= size);

    word_t prev_flags = get_prev_flags(block);
    size_t remainder_size = size - asize;

    if (remainder_size >= min_block_size) {
        write_block(block, asize, true, prev_flags);

        block_t *remainder = find_next(block);
        write_block(remainder, remainder_size, false, prev_alloc_mask);
        set_prev_flags(find_next(remainder), free_prev_flags(remainder_size));
        insert_free(remainder);
    } else {
        write_block(block, size, true, prev_flags);
        set_prev_flags(find_next(block), prev_alloc_mask);
    }
}

/**
 * @brief Finds a suitable free block starting at the request's size class.
 *
 * Mini requests first check the mini list. For each ordinary class, the search
 * returns an exact fit immediately or compares up to 16 fitting candidates.
 *
 * @param[in] asize Required total block size in bytes.
 * @return A fitting free block, or NULL if no fit is available.
 */
static block_t *find_fit(size_t asize) {
    const size_t fit_limit = 16;
    size_t first = size_class(asize);

    if (first == 0) {
        if (free_heads[0] != NULL) {
            return free_heads[0];
        }
        first = 1;
    }

    for (size_t index = first; index < NUM_CLASSES; index++) {
        block_t *best = NULL;
        size_t best_size = 0;
        size_t fits = 0;

        for (block_t *block = free_heads[index]; block != NULL;
             block = block->links.next) {
            size_t size = get_size(block);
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
            fits++;
            if (fits == fit_limit) {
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
 * @brief Checks listed block bounds, size classes, links, and counts.
 * @param[in] free_count Number of free blocks found in the physical heap walk.
 * @param[in] epilogue Address of the heap's epilogue header.
 * @param[in] line Source line to report in diagnostics.
 * @return True if the checks pass.
 */
static bool check_free_lists(size_t free_count, uintptr_t epilogue, int line) {
    size_t listed = 0;
    uintptr_t first = (uintptr_t)heap_start;

    for (size_t index = 0; index < NUM_CLASSES; index++) {
        block_t *prev = NULL;

        for (block_t *node = free_heads[index]; node != NULL;
             node = node->links.next) {
            uintptr_t addr = (uintptr_t)node;
            if (listed == free_count || addr < first || addr >= epilogue ||
                (addr - first) % dsize != 0 ||
                epilogue - addr < min_block_size) {
                fprintf(stderr,
                        "mm_checkheap (line %d): bad node %p in class %zu\n",
                        line, (void *)node, index);
                return false;
            }

            size_t size = get_size(node);
            if (get_alloc(node) || size < min_block_size ||
                size > epilogue - addr || size_class(size) != index ||
                node->links.prev != prev) {
                fprintf(stderr,
                        "mm_checkheap (line %d): bad entry %p in class %zu\n",
                        line, (void *)node, index);
                return false;
            }

            prev = node;
            listed++;
        }
    }

    if (listed != free_count) {
        fprintf(stderr,
                "mm_checkheap (line %d): %zu listed, %zu free in heap\n", line,
                listed, free_count);
        return false;
    }
    return true;
}

/**
 * @brief Checks heap boundaries, block metadata, and the free lists.
 * @param[in] line Source line to report in diagnostics.
 * @return True if the heap is uninitialized or passes the consistency checks.
 */
bool mm_checkheap(int line) {
    if (heap_start == NULL) {
        return true;
    }

    uintptr_t lo = (uintptr_t)mem_heap_lo();
    uintptr_t hi = (uintptr_t)mem_heap_hi();
    if (hi < lo || hi - lo < dsize - 1 || lo % dsize != 0) {
        fprintf(stderr, "mm_checkheap (line %d): invalid heap bounds\n", line);
        return false;
    }

    uintptr_t epilogue = hi - (wsize - 1);
    if ((uintptr_t)heap_start != lo + wsize ||
        *(const word_t *)lo != pack(0, true, 0)) {
        fprintf(stderr,
                "mm_checkheap (line %d): invalid prologue or heap start\n",
                line);
        return false;
    }

    word_t prev_flags = prev_alloc_mask;
    size_t free_count = 0;
    block_t *block = heap_start;

    for (; (uintptr_t)block < epilogue; block = find_next(block)) {
        size_t size = get_size(block);
        if (size < min_block_size || size > epilogue - (uintptr_t)block) {
            fprintf(stderr, "mm_checkheap (line %d): invalid size %zu at %p\n",
                    line, size, (void *)block);
            return false;
        }

        void *payload = header_to_payload(block);
        if ((uintptr_t)payload % dsize != 0) {
            fprintf(stderr, "mm_checkheap (line %d): unaligned payload at %p\n",
                    line, payload);
            return false;
        }

        bool alloc = get_alloc(block);
        word_t expected = pack(size, alloc, prev_flags);
        if (block->header != expected) {
            fprintf(stderr,
                    "mm_checkheap (line %d): invalid header at %p, "
                    "got 0x%" PRIx64 ", expected 0x%" PRIx64 "\n",
                    line, (void *)block, block->header, expected);
            return false;
        }

        if (!alloc) {
            if ((prev_flags & prev_alloc_mask) == 0 ||
                (size > min_block_size && *header_to_footer(block) != size)) {
                fprintf(stderr,
                        "mm_checkheap (line %d): invalid free block at %p\n",
                        line, (void *)block);
                return false;
            }
            free_count++;
        }

        prev_flags = alloc ? prev_alloc_mask : free_prev_flags(size);
    }

    if (block->header != pack(0, true, prev_flags)) {
        fprintf(stderr, "mm_checkheap (line %d): invalid epilogue at %p\n",
                line, (void *)block);
        return false;
    }

    return check_free_lists(free_count, epilogue, line);
}

/**
 * @brief Initializes the heap boundaries and segregated free lists.
 * @return True if the initial free block was created successfully.
 */
bool mm_init(void) {
    word_t *start = mem_sbrk((intptr_t)dsize);
    if (start == (void *)-1) {
        return false;
    }

    start[0] = pack(0, true, 0);
    heap_start = (block_t *)&start[1];
    write_epilogue(heap_start, prev_alloc_mask);

    for (size_t index = 0; index < NUM_CLASSES; index++) {
        free_heads[index] = NULL;
    }

    return extend_heap(chunksize) != NULL;
}

/**
 * @brief Allocates an aligned payload of the requested size.
 * @param[in] size Requested payload size in bytes.
 * @return A payload pointer, or NULL on a zero request or allocation failure.
 */
void *malloc(size_t size) {
    dbg_requires(mm_checkheap(__LINE__));

    size_t asize;      // Adjusted block size
    size_t extendsize; // Amount to extend heap if no fit is found
    block_t *block;
    void *bp = NULL;

    // Initialize heap if it isn't initialized
    if (heap_start == NULL) {
        if (!(mm_init())) {
            dbg_printf("Problem initializing heap. Likely due to sbrk");
            return NULL;
        }
    }

    // Ignore spurious request
    if (size == 0) {
        dbg_ensures(mm_checkheap(__LINE__));
        return bp;
    }

    // Adjust block size to include overhead and to meet alignment requirements
    if (size > SIZE_MAX - wsize - (dsize - 1)) {
        return NULL;
    }
    asize = max(min_block_size, round_up(size + wsize, dsize));

    // Search the free list for a fit
    block = find_fit(asize);

    // If no fit is found, request more memory, and then and place the block
    if (block == NULL) {
        // Always request at least chunksize
        extendsize = max(asize, chunksize);
        block = extend_heap(extendsize);
        // extend_heap returns an error
        if (block == NULL) {
            return bp;
        }
    }

    // The block should be marked as free
    dbg_assert(!get_alloc(block));
    remove_free(block);
    place_block(block, asize);
    bp = header_to_payload(block);

    dbg_ensures(mm_checkheap(__LINE__));
    return bp;
}

/**
 * @brief Frees a block and coalesces it with any adjacent free blocks.
 * @param[in] bp Pointer to a live payload, or NULL for a no-op.
 */
void free(void *bp) {
    dbg_requires(mm_checkheap(__LINE__));

    if (bp == NULL) {
        return;
    }

    block_t *block = payload_to_header(bp);
    size_t size = get_size(block);

    // The block should be marked as allocated
    dbg_assert(get_alloc(block));

    // Mark the block as free
    write_block(block, size, false, get_prev_flags(block));

    // Try to coalesce the block with its neighbors
    coalesce_block(block);

    dbg_ensures(mm_checkheap(__LINE__));
}

/**
 * @brief Resizes an allocation by allocating, copying, and freeing.
 *
 * If a nonzero allocation fails, the original block remains valid.
 *
 * @param[in] ptr Existing payload pointer, or NULL for a fresh allocation.
 * @param[in] size New payload size in bytes. A zero size frees ptr.
 * @return The new payload, or NULL if size is zero or allocation fails.
 */
void *realloc(void *ptr, size_t size) {
    size_t copysize;
    void *newptr;

    // If size == 0, then free block and return NULL
    if (size == 0) {
        free(ptr);
        return NULL;
    }

    // If ptr is NULL, then equivalent to malloc
    if (ptr == NULL) {
        return malloc(size);
    }

    // Otherwise, proceed with reallocation
    newptr = malloc(size);

    // If malloc fails, the original block is left untouched
    if (newptr == NULL) {
        return NULL;
    }

    block_t *block = payload_to_header(ptr);
    // Copy the old data
    copysize = get_payload_size(block); // gets size of old payload
    if (size < copysize) {
        copysize = size;
    }
    memcpy(newptr, ptr, copysize);

    // Free the old block
    free(ptr);

    return newptr;
}

/**
 * @brief Allocates and zeroes an array after checking for size overflow.
 * @param[in] elements Number of elements.
 * @param[in] size Size of each element in bytes.
 * @return The zeroed payload, or NULL for an empty request or failure.
 */
void *calloc(size_t elements, size_t size) {
    void *bp;
    size_t asize = elements * size;

    if (elements == 0) {
        return NULL;
    }
    if (asize / elements != size) {
        // Multiplication overflowed
        return NULL;
    }

    bp = malloc(asize);
    if (bp == NULL) {
        return NULL;
    }

    // Initialize all bits to 0
    memset(bp, 0, asize);

    return bp;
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
