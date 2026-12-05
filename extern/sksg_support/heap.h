/*
 * Minimal binary min-heap for SKSG's fiedRoundEigScore.c.
 *
 * This is OUR code, not vendored. The SKSG README points at
 * https://github.com/armon/c-minheap-indirect but states that implementation
 * "must be changed to store the table as a pointer" and to compare floats
 * rather than ints. That modified version was never published (it is absent
 * from both spectral_generation and generative_graph_models_global), so we
 * supply it here. See SKSG_README.md section 3 for the full evidence.
 *
 * Three independent reasons the stock implementation cannot be used:
 *   1. Including stock heap.h is a hard error -- fiedRoundEigScore.c defines
 *      `struct heap` and `struct heap_entry` itself at lines 28-42.
 *   2. Stock heap.c reaches entries through GET_ENTRY(), a two-level lookup
 *      over mmap'd pages via `void** mapping_table`. The modified struct has a
 *      flat `heap_entry* table` instead, so stock code would dereference a
 *      heap_entry* as a page directory.
 *   3. Stock heap_create() defaults a NULL comparator to compare_int_keys.
 *      SKSG passes NULL and uses double keys, so stock would silently misorder
 *      them rather than fail.
 *
 * IMPORTANT: this header deliberately leaves `heap` and `heap_entry`
 * INCOMPLETE. fiedRoundEigScore.c includes it at line 8 and then completes both
 * structs itself; defining them here too would reintroduce the redefinition
 * error in (1). heap.c completes them with a layout matching
 * fiedRoundEigScore.c exactly -- the two must be kept in sync.
 */

#ifndef HEAP_H
#define HEAP_H

typedef struct heap heap;
typedef struct heap_entry heap_entry;

/*
 * Initialize a heap. initial_size <= 0 selects a default capacity.
 * comp_func == NULL selects a comparator treating keys as `double *`, which is
 * the case SKSG actually exercises: heap_create(&hAdd, 0, NULL) with keys from
 * `double* value = malloc(sizeof(double))` (fiedRoundEigScore.c:185).
 */
void heap_create(heap *h, int initial_size, int (*comp_func)(void *, void *));

/*
 * Insert one (key, value) pair. Both pointers are stored, not copied; the
 * caller retains ownership and must keep them alive for the heap's lifetime.
 */
void heap_insert(heap *h, void *key, void *value);

/*
 * Pop the smallest key. Returns 1 and writes through key/value; returns 0 and
 * leaves them untouched if the heap is empty. Callers assign to a bool.
 */
int heap_delmin(heap *h, void **key, void **value);

/* Release internal storage. Does NOT free caller-owned keys or values. */
void heap_destroy(heap *h);

/* Number of entries currently held. */
int heap_size(heap *h);

#endif /* HEAP_H */
