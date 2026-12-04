import Metal
for d in MTLCopyAllDevices() { print(d.name, "maxThreadgroupMemoryLength:", d.maxThreadgroupMemoryLength) }
