#import <Metal/Metal.h>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#include <cstdint>

// Read-only measurements; no allocator hooks or runtime changes.
extern "C" int ct2_precision_memory(uint64_t* values) {
  @autoreleasepool {
    rusage_info_v4 usage{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4,
                       reinterpret_cast<rusage_info_t*>(&usage))) return -1;
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    values[0] = usage.ri_phys_footprint;
    values[1] = usage.ri_lifetime_max_phys_footprint;
    values[2] = device.currentAllocatedSize;
    values[3] = usage.ri_resident_size;
    values[4] = usage.ri_pageins;
    return device ? 0 : -2;
  }
}
