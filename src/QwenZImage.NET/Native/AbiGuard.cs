using System.Runtime.InteropServices;

namespace QwenZImage.NET.Native;

/// <summary>
/// Checks the native ABI version and every POD struct size once per process.
/// A packing mismatch would otherwise silently corrupt the request struct, so
/// this fails fast with an actionable message.
/// </summary>
internal static unsafe class AbiGuard
{
    private static int _verified;
    // 0 = not probed, 1 = no editing support, 2 = editing support verified.
    private static int _editState;
    // 0 = not probed, 1 = no ControlNet support, 2 = ControlNet support verified.
    private static int _controlState;
    // 0 = not probed, 1 = no advanced editing, 2 = advanced editing verified.
    private static int _advState;
    // 0 = not probed, 1 = no Z-Image inpainting, 2 = inpainting verified.
    private static int _inpaintState;
    // 0 = not probed, 1 = no identity reference, 2 = identity reference verified.
    private static int _identityRefState;
    // 0 = not probed, 1 = no low-VRAM profile, 2 = low-VRAM profile verified.
    private static int _lowVramState;
    // 0 = not probed, 1 = no Z-Image LoRA, 2 = Z-Image LoRA verified.
    private static int _zImageLoraState;
    // 0 = not probed, 1 = no combined ControlNet/inpaint + LoRA, 2 = verified.
    private static int _zImageLoraControlState;
    // 0 = not probed, 1 = no inpaint + LoRA, 2 = inpaint + LoRA verified.
    private static int _zImageInpaintLoraState;
    // 0 = not probed, 1 = no Qwen-Image 2.1 ControlNet, 2 = verified.
    private static int _qwen21ControlState;

    internal static void Verify()
    {
        if (Volatile.Read(ref _verified) == 1) return;

        uint nativeVersion = NativeMethods.AbiVersion();
        if (nativeVersion != NativeMethods.ExpectedAbiVersion)
        {
            throw new QziException(QziStatus.Unsupported,
                $"Native qzi ABI version {nativeVersion} does not match the managed wrapper " +
                $"(expected {NativeMethods.ExpectedAbiVersion}). Rebuild the native library from " +
                "the matching native/include/qzi.h.");
        }

        nuint* sizes = stackalloc nuint[LayoutSlots.Count];
        int status = NativeMethods.AbiLayout(sizes, (nuint)LayoutSlots.Count);
        if (status != 0)
        {
            throw new QziException(QziStatus.InternalError,
                "qzi_abi_layout failed; the native library did not report struct sizes.");
        }

        Check("qzi_engine_config", sizes[LayoutSlots.EngineConfig], sizeof(QziEngineConfig));
        Check("qzi_qwen21_request", sizes[LayoutSlots.Qwen21Request], sizeof(QziQwen21Request));
        Check("qzi_zimage_request", sizes[LayoutSlots.ZImageRequest], sizeof(QziZImageRequest));
        Check("qzi_callbacks", sizes[LayoutSlots.Callbacks], sizeof(QziCallbacks));
        Check("qzi_image", sizes[LayoutSlots.Image], sizeof(QziImage));
        Check("qzi_health", sizes[LayoutSlots.Health], sizeof(QziHealth));

        Volatile.Write(ref _verified, 1);
    }

    /// <summary>
    /// True when the loaded library implements the additive ABI v1 image-edit
    /// surface. Editing was added WITHOUT bumping QZI_ABI_VERSION, so the only
    /// safe test is export discovery: an older v1 library has none of the three
    /// symbols. The result is cached per process (one library is loaded once).
    /// A library that declares the feature but reports a different edit struct
    /// size fails fast through <see cref="Check"/>.
    /// </summary>
    internal static bool Qwen21EditSupported
    {
        get
        {
            int state = Volatile.Read(ref _editState);
            if (state != 0) return state == 2;
            // A P/Invoke inside Verify() triggers the DllImportResolver, which
            // records the handle used by the export probe below.
            Verify();
            bool supported = ProbeEditFeatures();
            Volatile.Write(ref _editState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeEditFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_qwen21_edit_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_qwen21_edit", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureQwen21Edit) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_qwen21_edit_request", nativeSize, sizeof(QziQwen21EditRequest));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements the additive ABI v1 Z-Image
    /// Turbo Fun ControlNet Union surface. Like editing, this was added WITHOUT
    /// bumping QZI_ABI_VERSION, so the only safe test is export discovery: an
    /// older v1 library has none of the control symbols. The result is cached
    /// per process. A library that declares the feature but reports a different
    /// control struct size fails fast through <see cref="Check"/>.
    /// </summary>
    internal static bool ZImageControlSupported
    {
        get
        {
            int state = Volatile.Read(ref _controlState);
            if (state != 0) return state == 2;
            // A P/Invoke inside Verify() triggers the DllImportResolver, which
            // records the handle used by the export probe below.
            Verify();
            bool supported = ProbeControlFeatures();
            Volatile.Write(ref _controlState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeControlFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_zimage_control_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_zimage_control", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureZImageControl) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_zimage_control_request", nativeSize, sizeof(QziZImageControlRequest));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements the third additive ABI v1
    /// increment: advanced Qwen-Image 2.1 editing (Red Canvas outpainting,
    /// LanPaint model modes, RGBA output). An older v1 library has neither
    /// <c>qzi_generate_qwen21_edit_ex</c> nor the 0x4 feature bit, so export
    /// discovery plus a sizeof check is the only safe probe. The basic edit
    /// surface is required as well because the advanced request embeds it.
    /// </summary>
    internal static bool Qwen21EditAdvSupported
    {
        get
        {
            int state = Volatile.Read(ref _advState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = Qwen21EditSupported && ProbeEditAdvFeatures();
            Volatile.Write(ref _advState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeEditAdvFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_qwen21_edit_ex_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_qwen21_edit_ex", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureQwen21EditAdv) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_qwen21_edit_ex_request", nativeSize, sizeof(QziQwen21EditExRequest));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements the fourth additive ABI v1
    /// increment: Z-Image Union 2.x mask inpainting. The inpaint request embeds
    /// the ordinary ControlNet request, so <see cref="ZImageControlSupported"/>
    /// is a hard prerequisite: a library without ControlNet (or with a
    /// mismatching control layout) cannot support inpainting. Like the three
    /// increments above, this was added WITHOUT bumping QZI_ABI_VERSION, so
    /// export discovery of BOTH the generate symbol and its layout export plus
    /// a sizeof check is the only safe probe.
    /// </summary>
    internal static bool ZImageInpaintSupported
    {
        get
        {
            int state = Volatile.Read(ref _inpaintState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = ZImageControlSupported && ProbeInpaintFeatures();
            Volatile.Write(ref _inpaintState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeInpaintFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_zimage_inpaint_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_zimage_inpaint", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureZImageInpaint) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_zimage_inpaint_request", nativeSize, sizeof(QziZImageInpaintRequest));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements the fifth additive ABI v1
    /// increment: Qwen-Image 2.1 identity reference (WanGP image_refs / "I").
    /// The request embeds only the ordinary qwen21 request, so unlike advanced
    /// editing / inpainting it has NO prerequisite on another optional feature.
    /// Export discovery plus a sizeof check is the only safe probe.
    /// </summary>
    internal static bool Qwen21IdentityRefSupported
    {
        get
        {
            int state = Volatile.Read(ref _identityRefState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = ProbeIdentityRefFeatures();
            Volatile.Write(ref _identityRefState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeIdentityRefFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_qwen21_identity_ref_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_qwen21_identity_ref", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureQwen21IdentityRef) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_qwen21_identity_ref_request", nativeSize,
              sizeof(QziQwen21IdentityRefRequest));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements the sixth additive ABI v1
    /// increment: low-VRAM / memory profile. Export discovery of all three
    /// symbols (feature query, layout, setter) plus a sizeof check is the only
    /// safe probe; a v1 library predating it has none of them.
    /// </summary>
    internal static bool LowVramSupported
    {
        get
        {
            int state = Volatile.Read(ref _lowVramState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = ProbeLowVramFeatures();
            Volatile.Write(ref _lowVramState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeLowVramFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_memory_plan_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_engine_set_memory_profile", out _) ||
            !NativeLibrary.TryGetExport(handle, "qzi_engine_memory_plan", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureLowVram) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_memory_plan", nativeSize, sizeof(QziMemoryPlan));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements the seventh additive ABI v1
    /// increment: Z-Image LoRA adapters on plain text-to-image requests. The
    /// request embeds the ordinary zimage request, so no other optional feature
    /// is a prerequisite. Export discovery of the feature query, the layout and
    /// the generate symbol plus a sizeof check is the only safe probe; a v1
    /// library predating it has none of them.
    /// </summary>
    internal static bool ZImageLoraSupported
    {
        get
        {
            int state = Volatile.Read(ref _zImageLoraState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = ProbeZImageLoraFeatures();
            Volatile.Write(ref _zImageLoraState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeZImageLoraFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_zimage_lora_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_zimage_lora", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureZImageLora) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_zimage_lora_request", nativeSize, sizeof(QziZImageLoraRequest));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements the eighth additive ABI v1
    /// increment: Z-Image ControlNet / inpaint combined with a LoRA adapter.
    /// The combined requests embed the ordinary ControlNet / inpaint request,
    /// so <see cref="ZImageControlSupported"/> and
    /// <see cref="ZImageLoraSupported"/> are hard prerequisites. Export
    /// discovery of the feature query, both layout exports and both generate
    /// symbols plus sizeof checks is the only safe probe; a v1 library
    /// predating this increment has none of them.
    /// </summary>
    internal static bool ZImageLoraControlSupported
    {
        get
        {
            int state = Volatile.Read(ref _zImageLoraControlState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = ZImageControlSupported && ZImageLoraSupported &&
                             ProbeZImageLoraControlFeatures();
            Volatile.Write(ref _zImageLoraControlState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeZImageLoraControlFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_zimage_control_lora_layout",
                                        out IntPtr controlLayout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_zimage_inpaint_lora_layout",
                                        out IntPtr inpaintLayout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_zimage_control_lora", out _) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_zimage_inpaint_lora", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureZImageLoraControl) == 0) return false;

        Check("qzi_zimage_control_lora_request",
              ((delegate* unmanaged<nuint>)controlLayout)(),
              sizeof(QziZImageControlLoraRequest));
        Check("qzi_zimage_inpaint_lora_request",
              ((delegate* unmanaged<nuint>)inpaintLayout)(),
              sizeof(QziZImageInpaintLoraRequest));
        return true;
    }

    /// <summary>
    /// True when the loaded library implements inpaint combined with a LoRA
    /// adapter. The inpaint request embeds the ControlNet request, so both
    /// <see cref="ZImageInpaintSupported"/> and
    /// <see cref="ZImageLoraControlSupported"/> are hard prerequisites.
    /// </summary>
    internal static bool ZImageInpaintLoraSupported
    {
        get
        {
            int state = Volatile.Read(ref _zImageInpaintLoraState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = ZImageInpaintSupported && ZImageLoraControlSupported;
            Volatile.Write(ref _zImageInpaintLoraState, supported ? 2 : 1);
            return supported;
        }
    }

    /// <summary>
    /// True when the loaded library implements the ninth additive ABI v1
    /// increment: Qwen-Image 2.1 Fun ControlNet-Union. The control request
    /// embeds only the ordinary qwen21 request (which already carries the
    /// LoRA fields), so no other optional feature is a prerequisite. Export
    /// discovery of the feature query, the layout export and the generate
    /// symbol plus a sizeof check is the only safe probe; a v1 library
    /// predating this increment has none of them.
    /// </summary>
    internal static bool Qwen21ControlSupported
    {
        get
        {
            int state = Volatile.Read(ref _qwen21ControlState);
            if (state != 0) return state == 2;
            Verify();
            bool supported = ProbeQwen21ControlFeatures();
            Volatile.Write(ref _qwen21ControlState, supported ? 2 : 1);
            return supported;
        }
    }

    private static bool ProbeQwen21ControlFeatures()
    {
        IntPtr handle = NativeLibraryLoader.Handle;
        if (handle == IntPtr.Zero) return false;
        if (!NativeLibrary.TryGetExport(handle, "qzi_abi_features", out IntPtr features) ||
            !NativeLibrary.TryGetExport(handle, "qzi_qwen21_control_layout", out IntPtr layout) ||
            !NativeLibrary.TryGetExport(handle, "qzi_generate_qwen21_control", out _))
            return false;

        uint bits = ((delegate* unmanaged<uint>)features)();
        if ((bits & NativeMethods.FeatureQwen21Control) == 0) return false;

        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Check("qzi_qwen21_control_request", nativeSize,
              sizeof(QziQwen21ControlRequest));
        return true;
    }

    private static void Check(string name, nuint native, int managed)
    {
        if (native != (nuint)managed)
        {
            throw new QziException(QziStatus.Unsupported,
                $"ABI layout mismatch for {name}: native {native} bytes, managed {managed} bytes. " +
                "The struct declaration and native/include/qzi.h have drifted apart.");
        }
    }
}

/// <summary>Maps native status codes onto the managed exception.</summary>
internal static class NativeError
{
    internal static unsafe string Read(byte* buffer)
        => Marshal.PtrToStringUTF8((IntPtr)buffer) ?? string.Empty;

    internal static unsafe QziException ToException(int status, byte* buffer)
    {
        string message = Read(buffer);
        if (message.Length == 0)
        {
            IntPtr text = NativeMethods.StatusText(status);
            message = Marshal.PtrToStringUTF8(text) ?? $"native error {status}";
        }
        return new QziException((QziStatus)status, message);
    }
}
