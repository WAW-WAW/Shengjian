using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;

internal static class Gpu
{
    // Load the display driver's system DLL. No toolkit installation is needed.
    private const string Driver = "nvcuda.dll";
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuInit(uint flags);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDriverGetVersion(out int version);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDeviceGetCount(out int count);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDeviceGet(out int device, int ordinal);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDeviceGetAttribute(out int value, int attr, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDeviceGetName(StringBuilder name, int length, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDeviceGetUuid_v2([Out] byte[] uuid, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDevicePrimaryCtxRetain(out IntPtr ctx, int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuDevicePrimaryCtxRelease_v2(int device);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuCtxPushCurrent_v2(IntPtr ctx);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuCtxPopCurrent_v2(out IntPtr ctx);
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32), DllImport(Driver)] static extern int cuMemGetInfo_v2(out UIntPtr free, out UIntPtr total);

    internal sealed class Card { public string Name, Id; public ulong Free; }

    // BF16 matrices always resident in this release: AR embeddings and 24 blocks,
    // plus the main attention/FFN matrices in 22 Flow blocks. Runtime workspaces
    // and the vocoder add to this necessary lower bound.
    const ulong WeightFloor = 1381395712UL;

    static ulong FreeBytes(int device)
    {
        IntPtr ctx, popped;
        UIntPtr free, total;
        if (cuDevicePrimaryCtxRetain(out ctx, device) != 0) return 0;
        try {
            if (cuCtxPushCurrent_v2(ctx) != 0) return 0;
            try { return cuMemGetInfo_v2(out free, out total) == 0 ? free.ToUInt64() : 0; }
            finally { cuCtxPopCurrent_v2(out popped); }
        } finally { cuDevicePrimaryCtxRelease_v2(device); }
    }

    internal static List<Card> Visible()
    {
        int count, version;
        try {
            if (cuInit(0) != 0 || cuDeviceGetCount(out count) != 0 || count == 0)
                throw new InvalidOperationException("未检测到可用的 NVIDIA CUDA 显卡。请检查显卡与驱动。");
            if (cuDriverGetVersion(out version) != 0 || version < 13000)
                throw new InvalidOperationException("当前 NVIDIA 驱动不支持 CUDA 13，请更新显卡驱动后重试。");
        } catch (DllNotFoundException) {
            throw new InvalidOperationException("未找到 NVIDIA 显卡驱动。请安装与显卡匹配的 NVIDIA 驱动。");
        }
        var cards = new List<Card>();
        bool capable = false;
        for (int i = 0; i < count; i++) {
            int device, major;
            if (cuDeviceGet(out device, i) != 0 || cuDeviceGetAttribute(out major, 75, device) != 0 || major < 8) continue;
            capable = true;
            var name = new StringBuilder(128);
            var bytes = new byte[16];
            if (cuDeviceGetName(name, name.Capacity, device) != 0 || cuDeviceGetUuid_v2(bytes, device) != 0) continue;
            ulong free = FreeBytes(device);
            if (free < WeightFloor) continue;
            string hex = BitConverter.ToString(bytes).Replace("-", "").ToLowerInvariant();
            string id = "GPU-"+hex.Substring(0,8)+"-"+hex.Substring(8,4)+"-"+hex.Substring(12,4)+"-"+hex.Substring(16,4)+"-"+hex.Substring(20);
            cards.Add(new Card { Name=name.ToString(), Id=id, Free=free });
        }
        if (cards.Count == 0)
            throw new InvalidOperationException(capable ? "可用显存不足或显卡正被占用。请释放显存后重试。" : "当前显卡缺少此模型需要的原生 BF16 支持（计算能力 8.0 及以上）。");
        return cards.OrderByDescending(c => c.Free).ToList();
    }
}
