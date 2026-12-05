/*
 * Binary min-heap over a flat array, supplying the unpublished "modified"
 * c-minheap-indirect that SKSG's fiedRoundEigScore.c expects. See heap.h for
 * why the stock implementation cannot be used.
 */

#include "heap.h"

#include <stdlib.h>

#define HEAP_DEFAULT_CAPACITY 512

/*
 * Layout must match fiedRoundEigScore.c lines 28-42 exactly. The trailing two
 * int fields are vestigial names inherited from the paged upstream design; we
 * reuse them as capacity bookkeeping for the flat table. That is safe because
 * fiedRoundEigScore.c only ever touches the heap through the functions below --
 * it never reads a struct field directly (verified by grep).
 */
typedef struct heap_entry {
    void *key;
    void *value;
} heap_entry;

typedef struct heap {
    int (*compare_func)(void *, void *);
    int active_entries;
    int minimum_pages;   /* reused: initial/minimum capacity, in entries */
    int allocated_pages; /* reused: current capacity, in entries */
    heap_entry *table;
} heap;

/*
 * Default comparator. SKSG's keys are pointers to doubles; the stock library
 * defaults to comparing keys as signed ints, which is the silent-misordering
 * bug this replaces. Returns -1 / 0 / 1 as the upstream contract specifies.
 */
static int compare_double_keys(void *a, void *b)
{
    double x = *(double *)a;
    double y = *(double *)b;

    if (x < y) return -1;
    if (x > y) return 1;
    return 0;
}

static void swap_entries(heap_entry *a, heap_entry *b)
{
    heap_entry tmp = *a;
    *a = *b;
    *b = tmp;
}

void heap_create(heap *h, int initial_size, int (*comp_func)(void *, void *))
{
    if (initial_size <= 0)
        initial_size = HEAP_DEFAULT_CAPACITY;
    if (comp_func == NULL)
        comp_func = compare_double_keys;

    h->compare_func = comp_func;
    h->active_entries = 0;
    h->minimum_pages = initial_size;
    h->table = (heap_entry *)malloc((size_t)initial_size * sizeof(heap_entry));
    h->allocated_pages = (h->table != NULL) ? initial_size : 0;
}

int heap_size(heap *h)
{
    return h->active_entries;
}

void heap_insert(heap *h, void *key, void *value)
{
    int i;

    if (h->active_entries >= h->allocated_pages) {
        int new_cap = (h->allocated_pages > 0)
                          ? h->allocated_pages * 2
                          : HEAP_DEFAULT_CAPACITY;
        heap_entry *grown = (heap_entry *)realloc(
            h->table, (size_t)new_cap * sizeof(heap_entry));
        if (grown == NULL)
            return; /* out of memory: drop the insert rather than corrupt */
        h->table = grown;
        h->allocated_pages = new_cap;
    }

    i = h->active_entries++;
    h->table[i].key = key;
    h->table[i].value = value;

    /* sift up */
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (h->compare_func(h->table[parent].key, h->table[i].key) <= 0)
            break;
        swap_entries(&h->table[parent], &h->table[i]);
        i = parent;
    }
}

int heap_delmin(heap *h, void **key, void **value)
{
    int i = 0;

    if (h->active_entries == 0)
        return 0;

    *key = h->table[0].key;
    *value = h->table[0].value;

    h->active_entries--;
    if (h->active_entries == 0)
        return 1;

    /* move the last entry to the root, then sift down */
    h->table[0] = h->table[h->active_entries];
    for (;;) {
        int left = 2 * i + 1;
        int right = 2 * i + 2;
        int smallest = i;

        if (left < h->active_entries &&
            h->compare_func(h->table[left].key, h->table[smallest].key) < 0)
            smallest = left;
        if (right < h->active_entries &&
            h->compare_func(h->table[right].key, h->table[smallest].key) < 0)
            smallest = right;
        if (smallest == i)
            break;

        swap_entries(&h->table[i], &h->table[smallest]);
        i = smallest;
    }
    return 1;
}

void heap_destroy(heap *h)
{
    free(h->table);
    h->table = NULL;
    h->active_entries = 0;
    h->allocated_pages = 0;
    h->minimum_pages = 0;
}
