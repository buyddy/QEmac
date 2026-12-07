#pragma once
// [mac] <malloc.h> is Linux's: malloc_trim (give the allocator's free pages back) has no macOS call; a no-op
#include <stdlib.h>
static inline int malloc_trim(size_t) { return 0; }
