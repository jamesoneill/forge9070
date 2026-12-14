"""Small synchronous Vulkan compute probe for validation, never used by inference.

Use only with trusted shaders. Limit the ABI to little-endian 64-bit hosts,
one compute queue, one descriptor set, coherent mappings and 32-byte pushes.
"""
import ctypes as ct
import os
import struct
import sys
from contextlib import ExitStack

U32, U64, Ptr = ct.c_uint32, ct.c_uint64, ct.c_void_p
ref = ct.byref
STORAGE, COMPUTE_STAGE = 7, 0x20


def fields(label, spec, **extra):
    """Use native C alignment for this subset of the Vulkan 1.0 ABI."""
    types = dict(u=U32, size=U64, p=Ptr, **extra)
    members = [(k, types[t]) for t, k in (part.split(":") for part in spec.split())]
    return type(label, (ct.Structure,), {"_fields_": members})


HEADER = "u:sType p:next "
FLAGS = HEADER + "u:flags "
AppInfo = fields("AppInfo", HEADER + "p:app u:version p:engine u:engineVersion u:api")
InstanceInfo = fields("InstanceInfo", FLAGS + "p:app u:layers p:layerNames u:extensions p:extensionNames")
QueueProperties = fields("QueueProperties", "u:flags u:count u:bits u:x u:y u:z")
QueueInfo = fields("QueueInfo", FLAGS + "u:family u:count p:priorities")
DeviceInfo = fields("DeviceInfo", FLAGS + "u:count p:queues u:layers p:layersPtr u:extensions p:extensionsPtr p:features")
MemoryRequirements = fields("MemoryRequirements", "size:bytes size:alignment u:types")
MemoryInfo = fields("MemoryInfo", HEADER + "size:bytes u:index")
BufferInfo = fields("BufferInfo", FLAGS + "size:bytes u:usage u:sharing u:count p:families")
Binding = fields("Binding", "u:binding u:kind u:count u:stages p:samplers")
LayoutInfo = fields("LayoutInfo", FLAGS + "u:count p:bindings")
PipelineLayoutInfo = fields("PipelineLayoutInfo", FLAGS + "u:count p:layouts u:pushCount p:ranges")
ShaderInfo = fields("ShaderInfo", FLAGS + "size:bytes p:code")
StageInfo = fields("StageInfo", FLAGS + "u:stage p:module name:entry p:special", name=ct.c_char_p)
ComputeInfo = fields("ComputeInfo", FLAGS + "stage:stage p:layout p:base u:index", stage=StageInfo)
PoolInfo = fields("PoolInfo", FLAGS + "u:sets u:count p:sizes")
SetInfo = fields("SetInfo", HEADER + "p:pool u:count p:layouts")
BufferRange = fields("BufferRange", "p:buffer size:offset size:bytes")
WriteInfo = fields("WriteInfo", HEADER + "p:dst u:binding u:start u:count u:kind p:image p:buffer p:view")
CmdPoolInfo = fields("CmdPoolInfo", FLAGS + "u:family")
CmdInfo = fields("CmdInfo", HEADER + "p:pool u:level u:count")
BeginInfo = fields("BeginInfo", FLAGS + "p:inheritance")
Barrier = fields("Barrier", HEADER + "u:src u:dst")
SubmitInfo = fields("SubmitInfo", HEADER + "u:waitCount p:wait p:mask u:count p:commands u:signals p:signal")


def ptr(value):
    return ct.cast(ref(value), Ptr)


def check_spirv_header(code):
    """Check the fixed header before handing a trusted compiler output to Vulkan."""
    if len(code) < 20 or len(code) % 4:
        raise ValueError("Expected SPIR-V bytecode with a complete five-word header")
    magic, version, _, bound, schema = struct.unpack_from("<5I", code)
    if magic != 0x07230203 or bound == 0 or schema != 0:
        raise ValueError("Invalid SPIR-V header")
    if version not in (0x10000, 0x10100, 0x10200, 0x10300):
        raise ValueError("The probe's Vulkan 1.1 target supports SPIR-V 1.0 through 1.3")
    return version


class Probe(ExitStack):
    def __init__(self, code, sizes, index=0):
        super().__init__()
        if sys.byteorder != "little" or ct.sizeof(Ptr) != 8:
            raise RuntimeError("Requires a little-endian 64-bit Python runtime")
        self.spirv_version = check_spirv_header(code)
        self.vk = ct.WinDLL("vulkan-1.dll") if os.name == "nt" else ct.CDLL("libvulkan.so.1")
        try:
            self._setup(code, sizes, index)
        except BaseException:
            self.close()
            raise

    def _call(self, name, *args, check=True):
        # All handles, pointer arguments and VkDeviceSize use explicit ctypes.
        fn = getattr(self.vk, "vk" + name)
        fn.restype = ct.c_int32 if check else None
        result = fn(*args)
        if check and result:
            raise RuntimeError(f"vk{name} failed with VkResult {result}")

    def _void(self, name, *args):
        self._call(name, *args, check=False)

    def _create(self, kind, info, parent=None):
        result = Ptr()
        owner = () if parent is None else (parent,)
        self._call("Create" + kind, *owner, ref(info), None, ref(result))
        self.callback(self._void, "Destroy" + kind, *(() if kind == "Device" else owner), result, None)
        return result

    def _setup(self, code, sizes, index):
        # CI emits SPIR-V 1.3 for the engine's Vulkan 1.1 target.
        app = AppInfo(0, api=(1 << 22) | (1 << 12))
        instance = self._create("Instance", InstanceInfo(1, app=ptr(app)))
        count = U32()
        self._call("EnumeratePhysicalDevices", instance, ref(count), None)
        if not 0 <= index < count.value:
            raise RuntimeError(f"No Vulkan adapter {index}, available count {count.value}")
        devices = (Ptr * count.value)()
        self._call("EnumeratePhysicalDevices", instance, ref(count), devices)
        adapter = Ptr(devices[index])
        # VkPhysicalDeviceProperties starts with 5 uint32_t fields then deviceName[256].
        properties = (U64 * 512)()
        self._void("GetPhysicalDeviceProperties", adapter, ref(properties))
        self.name = bytes(properties)[20:276].split(b"\0", 1)[0].decode("utf8", "replace")
        api = ct.cast(properties, ct.POINTER(U32))[0]
        if api < app.api and self.spirv_version > 0x10000:
            raise RuntimeError("SPIR-V newer than 1.0 requires at least Vulkan 1.1")
        self._void("GetPhysicalDeviceQueueFamilyProperties", adapter, ref(count), None)
        queues = (QueueProperties * count.value)()
        self._void("GetPhysicalDeviceQueueFamilyProperties", adapter, ref(count), queues)
        family = next((i for i, q in enumerate(queues) if q.count and q.flags & 2), None)
        if family is None:
            raise RuntimeError("Device has no compute queue")
        priority = ct.c_float(1)
        queue_info = QueueInfo(2, None, 0, family, 1, ptr(priority))
        d = self.device = self._create("Device", DeviceInfo(3, None, 0, 1, ptr(queue_info)), adapter)
        self.queue = Ptr()
        self._void("GetDeviceQueue", d, family, 0, ref(self.queue))
        # MemoryTypeCount then 32 (propertyFlags, heapIndex) pairs and heap metadata.
        memory = (U64 * 128)()
        self._void("GetPhysicalDeviceMemoryProperties", adapter, ref(memory))
        types = ct.cast(memory, ct.POINTER(U32))
        self.maps = {}
        self.sizes = dict(sizes)
        bindings = (Binding * len(sizes))()
        ranges = (BufferRange * len(sizes))()
        # Free memory only after its bound buffer is destroyed, including on errors.
        allocations = self.enter_context(ExitStack())
        for i, (binding, size) in enumerate(sizes.items()):
            buf = self._create("Buffer", BufferInfo(12, None, 0, size, 0x20), d)
            req = MemoryRequirements()
            self._void("GetBufferMemoryRequirements", d, buf, ref(req))
            slot = next((j for j in range(types[0])
                         if req.types & (1 << j) and types[1 + 2*j] & 6 == 6), None)
            if slot is None:
                raise RuntimeError("Requires a host-visible coherent storage memory type")
            mem, mapped = Ptr(), Ptr()
            self._call("AllocateMemory", d, ref(MemoryInfo(5, None, req.bytes, slot)), None, ref(mem))
            allocations.callback(self._void, "FreeMemory", d, mem, None)
            self._call("BindBufferMemory", d, buf, mem, U64(0))
            self._call("MapMemory", d, mem, U64(0), U64(size), 0, ref(mapped))
            self.callback(self._void, "UnmapMemory", d, mem)
            self.maps[binding] = mapped
            ct.memset(mapped, 0, size)
            bindings[i] = Binding(binding, STORAGE, 1, COMPUTE_STAGE)
            ranges[i] = BufferRange(buf, 0, size)
        layout = self._create("DescriptorSetLayout", LayoutInfo(32, None, 0, len(sizes), ptr(bindings)), d)
        pool_size = (U32 * 2)(STORAGE, len(sizes))
        pool = self._create("DescriptorPool", PoolInfo(33, None, 0, 1, 1, ptr(pool_size)), d)
        self.descriptors = Ptr()
        self._call("AllocateDescriptorSets", d, ref(SetInfo(34, None, pool, 1, ptr(layout))), ref(self.descriptors))
        writes = (WriteInfo * len(sizes))()
        for i, binding in enumerate(sizes):
            writes[i] = WriteInfo(35, None, self.descriptors, binding, 0, 1, STORAGE, None, ptr(ranges[i]))
        self._void("UpdateDescriptorSets", d, len(sizes), writes, 0, None)
        push = (U32 * 3)(COMPUTE_STAGE, 0, 32)
        self.layout = self._create("PipelineLayout", PipelineLayoutInfo(30, None, 0, 1, ptr(layout), 1, ptr(push)), d)
        words = (U32 * (len(code) // 4)).from_buffer_copy(code)
        module = self._create("ShaderModule", ShaderInfo(16, None, 0, len(code), ptr(words)), d)
        stage = StageInfo(18, None, 0, COMPUTE_STAGE, module, b"main")
        info = ComputeInfo(29, None, 0, stage, self.layout)
        self.pipeline = Ptr()
        self._call("CreateComputePipelines", d, None, 1, ref(info), None, ref(self.pipeline))
        self.callback(self._void, "DestroyPipeline", d, self.pipeline, None)
        cmds = self._create("CommandPool", CmdPoolInfo(39, None, 2, family), d)
        self.cmd = Ptr()
        self._call("AllocateCommandBuffers", d, ref(CmdInfo(40, None, cmds, 0, 1)), ref(self.cmd))

    def write(self, binding, data):
        if len(data) > self.sizes[binding]:
            raise ValueError("Write exceeds mapped storage")
        ct.memmove(self.maps[binding], data, len(data))

    def read(self, binding):
        return ct.string_at(self.maps[binding], self.sizes[binding])

    def run(self, arguments, groups):
        if len(arguments) != 8 or any(not 0 <= n < 2**32 for n in arguments):
            raise ValueError("Invalid push constants")
        if len(groups) != 3 or any(not 1 <= n <= 65535 for n in groups):
            raise ValueError("Invalid dispatch")
        cmd = self.cmd
        self._call("BeginCommandBuffer", cmd, ref(BeginInfo(42, None, 1)))
        self._void("CmdBindPipeline", cmd, 1, self.pipeline)
        self._void("CmdBindDescriptorSets", cmd, 1, self.layout, 0, 1, ref(self.descriptors), 0, None)
        self._void("CmdPushConstants", cmd, self.layout, COMPUTE_STAGE, 0, 32, (U32 * 8)(*arguments))
        self._void("CmdDispatch", cmd, *groups)
        # Make compute writes visible to host reads and subsequent dispatches.
        barrier = Barrier(46, None, 0x40, 0x2000 | 0x20 | 0x40)
        self._void("CmdPipelineBarrier", cmd, 0x800, 0x4000 | 0x800, 0, 1, ref(barrier), 0, None, 0, None)
        self._call("EndCommandBuffer", cmd)
        submit = SubmitInfo(4, None, 0, None, None, 1, ptr(cmd))
        self._call("QueueSubmit", self.queue, 1, ref(submit), None)
        self._call("QueueWaitIdle", self.queue)
