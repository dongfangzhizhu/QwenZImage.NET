using System.Runtime.InteropServices;

namespace QwenZImage.NET.Native;

/// <summary>
/// Source-generated P/Invoke over the stable C ABI declared in
/// <c>native/include/qzi.h</c>. Every parameter is blittable: no reflection,
/// no runtime marshalling stubs, no string allocations on the generation path.
/// </summary>
internal static unsafe partial class NativeMethods
{
    // Platform-neutral name: resolves to QwenZImageNative.dll on Windows,
    // libQwenZImageNative.so on Linux and libQwenZImageNative.dylib on macOS.
    internal const string LibraryName = "QwenZImageNative";
    internal const uint ExpectedAbiVersion = 1;
    internal const int ErrorCapacity = 512;

    /// <summary>Capability bit for Qwen-Image 2.1 image editing.</summary>
    internal const uint FeatureQwen21Edit = 0x1u;

    /// <summary>Capability bit for Z-Image Turbo Fun ControlNet Union.</summary>
    internal const uint FeatureZImageControl = 0x2u;

    /// <summary>
    /// Capability bit for advanced Qwen-Image 2.1 editing (WanGP outpainting,
    /// LanPaint model modes and RGBA output). Added without bumping the ABI.
    /// </summary>
    internal const uint FeatureQwen21EditAdv = 0x4u;

    /// <summary>
    /// Capability bit for Z-Image Union 2.x inpaint (masked regeneration on
    /// the ControlNet Union weights). Added without bumping the ABI.
    /// </summary>
    internal const uint FeatureZImageInpaint = 0x8u;

    /// <summary>
    /// Capability bit for Qwen-Image 2.1 identity reference (WanGP image_refs /
    /// video_prompt_type "I"). Added without bumping the ABI.
    /// </summary>
    internal const uint FeatureQwen21IdentityRef = 0x10u;

    /// <summary>
    /// Capability bit for low-VRAM / memory profile (WanGP mmgp-style budgets).
    /// Added without bumping the ABI.
    /// </summary>
    internal const uint FeatureLowVram = 0x20u;

    /// <summary>
    /// Capability bit for Z-Image LoRA adapters (seventh additive ABI v1
    /// increment). Added without bumping the ABI.
    /// </summary>
    internal const uint FeatureZImageLora = 0x40u;

    /// <summary>
    /// Capability bit for Z-Image ControlNet / inpaint combined with a LoRA
    /// adapter (eighth additive ABI v1 increment). Covers both
    /// qzi_generate_zimage_control_lora and qzi_generate_zimage_inpaint_lora.
    /// Added without bumping the ABI.
    /// </summary>
    internal const uint FeatureZImageLoraControl = 0x80u;

    /// <summary>
    /// Capability bit for Qwen-Image 2.1 Fun ControlNet-Union (ninth additive
    /// ABI v1 increment). ControlNet + LoRA composes through the embedded
    /// base request's lora / lora_scale fields, so there is no separate
    /// control-LoRA bit. Added without bumping the ABI.
    /// </summary>
    internal const uint FeatureQwen21Control = 0x100u;

    [LibraryImport(LibraryName, EntryPoint = "qzi_abi_version")]
    internal static partial uint AbiVersion();

    [LibraryImport(LibraryName, EntryPoint = "qzi_status_text")]
    internal static partial IntPtr StatusText(int status);

    [LibraryImport(LibraryName, EntryPoint = "qzi_abi_layout")]
    internal static partial int AbiLayout(nuint* sizes, nuint count);

    [LibraryImport(LibraryName, EntryPoint = "qzi_engine_create")]
    internal static partial int EngineCreate(QziEngineConfig* config,
                                             IntPtr* outEngine,
                                             byte* error, nuint errorCap);

    [LibraryImport(LibraryName, EntryPoint = "qzi_engine_destroy")]
    internal static partial void EngineDestroy(IntPtr engine);

    [LibraryImport(LibraryName, EntryPoint = "qzi_engine_health")]
    internal static partial int EngineHealth(IntPtr engine, QziHealth* health,
                                             byte* error, nuint errorCap);

    [LibraryImport(LibraryName, EntryPoint = "qzi_engine_unload")]
    internal static partial int EngineUnload(IntPtr engine,
                                             byte* error, nuint errorCap);

    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_qwen21")]
    internal static partial int GenerateQwen21(IntPtr engine,
                                               QziQwen21Request* request,
                                               QziCallbacks* callbacks,
                                               QziImage* image,
                                               byte* error, nuint errorCap);

    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_zimage")]
    internal static partial int GenerateZImage(IntPtr engine,
                                               QziZImageRequest* request,
                                               QziCallbacks* callbacks,
                                               QziImage* image,
                                               byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1. Older libraries do not export this symbol, so the
    /// source-generated stub is resolved lazily: never call it until
    /// <see cref="AbiGuard.Qwen21EditSupported"/> has confirmed the export
    /// exists (otherwise an EntryPointNotFoundException escapes).
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_qwen21_edit")]
    internal static partial int GenerateQwen21Edit(IntPtr engine,
                                                   QziQwen21EditRequest* request,
                                                   QziCallbacks* callbacks,
                                                   QziImage* image,
                                                   byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1. Older libraries do not export this symbol, so the
    /// source-generated stub is resolved lazily: never call it until
    /// <see cref="AbiGuard.ZImageControlSupported"/> has confirmed the export
    /// exists (otherwise an EntryPointNotFoundException escapes). The layout
    /// export <c>qzi_zimage_control_layout</c> is probed on demand with
    /// <c>NativeLibrary.TryGetExport</c> in <see cref="AbiGuard"/> rather than
    /// bound here, matching the image-edit capability probe.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_zimage_control")]
    internal static partial int GenerateZImageControl(IntPtr engine,
                                                      QziZImageControlRequest* request,
                                                      QziCallbacks* callbacks,
                                                      QziImage* image,
                                                      byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1, third increment. Older libraries do not export this
    /// symbol, so never call it until
    /// <see cref="AbiGuard.Qwen21EditAdvSupported"/> has confirmed the export
    /// exists. The matching <c>qzi_qwen21_edit_ex_layout</c> is probed on
    /// demand with <c>NativeLibrary.TryGetExport</c> in <see cref="AbiGuard"/>.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_qwen21_edit_ex")]
    internal static partial int GenerateQwen21EditEx(IntPtr engine,
                                                      QziQwen21EditExRequest* request,
                                                      QziCallbacks* callbacks,
                                                      QziImage* image,
                                                      byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1, fourth increment. Older libraries do not export this
    /// symbol, so <see cref="AbiGuard"/> probes it with
    /// <c>NativeLibrary.TryGetExport</c> before reporting support. The bound
    /// stub is for callers (and tests) that have already established the
    /// capability; calling it on an older library would raise
    /// EntryPointNotFoundException.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_zimage_inpaint_layout")]
    internal static partial nuint ZImageInpaintLayout();

    /// <summary>
    /// Additive in ABI v1, fourth increment: Z-Image Union 2.x mask inpainting.
    /// Older libraries do not export this symbol, so never call it until
    /// <see cref="AbiGuard.ZImageInpaintSupported"/> has confirmed the export
    /// exists (otherwise an EntryPointNotFoundException escapes). The request
    /// embeds the ordinary ControlNet request as its first member.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_zimage_inpaint")]
    internal static partial int GenerateZImageInpaint(IntPtr engine,
                                                       QziZImageInpaintRequest* request,
                                                       QziCallbacks* callbacks,
                                                       QziImage* image,
                                                       byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1, fifth increment. Older libraries do not export this
    /// symbol, so never call it until
    /// <see cref="AbiGuard.Qwen21IdentityRefSupported"/> has confirmed the
    /// export exists (otherwise an EntryPointNotFoundException escapes).
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_qwen21_identity_ref")]
    internal static partial int GenerateQwen21IdentityRef(
                                    IntPtr engine,
                                    QziQwen21IdentityRefRequest* request,
                                    QziCallbacks* callbacks,
                                    QziImage* image,
                                    byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1, sixth increment (low-VRAM). Never call until
    /// <see cref="AbiGuard.LowVramSupported"/> has confirmed the exports exist.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_memory_plan_layout")]
    internal static partial nuint MemoryPlanLayout();

    [LibraryImport(LibraryName, EntryPoint = "qzi_engine_set_memory_profile")]
    internal static partial int EngineSetMemoryProfile(IntPtr engine, int profile,
                                                       byte* error, nuint errorCap);

    [LibraryImport(LibraryName, EntryPoint = "qzi_engine_memory_plan")]
    internal static partial int EngineMemoryPlan(IntPtr engine, QziMemoryPlan* plan,
                                                 byte* error, nuint errorCap);

    [LibraryImport(LibraryName, EntryPoint = "qzi_image_release")]
    internal static partial void ImageRelease(IntPtr engine, QziImage* image);

    /// <summary>
    /// Additive in ABI v1, seventh increment (Z-Image LoRA adapters). Never
    /// call until <see cref="AbiGuard.ZImageLoraSupported"/> has confirmed the
    /// exports exist.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_zimage_lora_layout")]
    internal static partial nuint ZImageLoraLayout();

    /// <summary>
    /// Additive in ABI v1, seventh increment: Z-Image LoRA on plain
    /// text-to-image requests. Older libraries do not export this symbol, so
    /// never call it until <see cref="AbiGuard.ZImageLoraSupported"/> has
    /// confirmed the export exists (otherwise an EntryPointNotFoundException
    /// escapes).
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_zimage_lora")]
    internal static partial int GenerateZImageLora(IntPtr engine,
                                                   QziZImageLoraRequest* request,
                                                   QziCallbacks* callbacks,
                                                   QziImage* image,
                                                   byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1, eighth increment (Z-Image ControlNet / inpaint +
    /// LoRA). Never call until <see cref="AbiGuard.ZImageLoraControlSupported"/>
    /// has confirmed the exports exist.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_zimage_control_lora_layout")]
    internal static partial nuint ZImageControlLoraLayout();

    [LibraryImport(LibraryName, EntryPoint = "qzi_zimage_inpaint_lora_layout")]
    internal static partial nuint ZImageInpaintLoraLayout();

    /// <summary>
    /// Additive in ABI v1, eighth increment: Z-Image ControlNet with a LoRA
    /// adapter. Older libraries do not export this symbol, so never call it
    /// until <see cref="AbiGuard.ZImageLoraControlSupported"/> has confirmed
    /// the export exists.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_zimage_control_lora")]
    internal static partial int GenerateZImageControlLora(
                                                   IntPtr engine,
                                                   QziZImageControlLoraRequest* request,
                                                   QziCallbacks* callbacks,
                                                   QziImage* image,
                                                   byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1, eighth increment: Z-Image inpaint with a LoRA
    /// adapter. Older libraries do not export this symbol, so never call it
    /// until <see cref="AbiGuard.ZImageInpaintLoraSupported"/> has confirmed
    /// the export exists.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_zimage_inpaint_lora")]
    internal static partial int GenerateZImageInpaintLora(
                                                   IntPtr engine,
                                                   QziZImageInpaintLoraRequest* request,
                                                   QziCallbacks* callbacks,
                                                   QziImage* image,
                                                   byte* error, nuint errorCap);

    /// <summary>
    /// Additive in ABI v1, ninth increment (Qwen-Image 2.1 Fun ControlNet-
    /// Union). Never call until <see cref="AbiGuard.Qwen21ControlSupported"/>
    /// has confirmed the exports exist.
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_qwen21_control_layout")]
    internal static partial nuint Qwen21ControlLayout();

    /// <summary>
    /// Additive in ABI v1, ninth increment: Qwen-Image 2.1 ControlNet. Older
    /// libraries do not export this symbol, so never call it until
    /// <see cref="AbiGuard.Qwen21ControlSupported"/> has confirmed the export
    /// exists (otherwise an EntryPointNotFoundException escapes).
    /// </summary>
    [LibraryImport(LibraryName, EntryPoint = "qzi_generate_qwen21_control")]
    internal static partial int GenerateQwen21Control(
                                                   IntPtr engine,
                                                   QziQwen21ControlRequest* request,
                                                   QziCallbacks* callbacks,
                                                   QziImage* image,
                                                   byte* error, nuint errorCap);
}
