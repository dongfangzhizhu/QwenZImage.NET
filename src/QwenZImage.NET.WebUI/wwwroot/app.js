/* QwenZImage.NET manual test console.
 * Wire format is snake_case JSON, matching the original Go WebUI API.
 * Everything here is plain browser JS: no build step, no Go, no dependencies.
 */
"use strict";

const $ = (id) => document.getElementById(id);

/* -------------------------------------------------------------- i18n */
// Same lightweight pattern as LongCatNative: data-i18n attributes + I18N
// dictionary + detectLanguage() + #btnLang. URL ?lang= has top priority.
const I18N = {
  en: {},
  zh: {
  "Manual test console · Qwen-Image 2.1 / Z-Image": "手动测试控制台 · Qwen-Image 2.1 / Z-Image",
  "Reference backend — not real inference.": "参考后端 —— 并非真实推理。",
  "The loaded native library is the deterministic test implementation: it emits pseudo-random pixels (noise). Steps / seed / guidance only drive the progress bar — no model is loaded and no diffusion happens.": "当前加载的原生库是确定性测试实现：输出伪随机像素（噪声）。步数 / 种子 / 引导系数只影响进度条 —— 不会加载模型，也没有扩散过程。",
  "To get real images you must do two things:": "要生成真实图像，需要完成两件事：",
  "Easiest:": "最简单的方法：",
  "Real weights required:": "需要真实权重：",
  "Manual download — exact addresses, resumable commands & config changes": "手动下载 —— 精确地址、可续传命令与配置修改",
  "Restart the WebUI afterwards": "之后重启 WebUI",
  "Request": "请求",
  "Model": "模型",
  "Model weights ↓": "模型权重 ↓",
  "Model weights": "模型权重",
  "Unload model": "卸载模型",
  "VRAM: auto": "显存：自动",
  "VRAM: high": "显存：高",
  "VRAM: balanced": "显存：均衡",
  "VRAM: low": "显存：低",
  "VRAM: lowest": "显存：最低",
  "Low-VRAM memory profile (WanGP mmgp-style budget)": "低显存模式（WanGP mmgp 风格预算）",
  "Preset": "预设",
  "optional": "可选",
  "Custom": "自定义",
  "Prompt": "提示词",
  "A quiet mountain lake at dawn, soft light, highly detailed": "黎明时宁静的山间湖泊，柔和光线，细节丰富",
  "Negative prompt": "反向提示词",
  "base tier only": "仅 base 层级",
  "blurry, low quality": "模糊，低质量",
  "Width": "宽度",
  "multiple of 32": "32 的倍数",
  "Height": "高度",
  "Seed": "种子",
  "Random seed": "随机种子",
  "Tier": "层级",
  "turbo (8 steps)": "turbo（8 步）",
  "base": "base",
  "Steps": "步数",
  "Guidance": "引导系数",
  "LoRA": "LoRA",
  "bare file name": "纯文件名",
  "bare file name · adapter directory": "纯文件名 · 适配器目录",
  "LoRA scale": "LoRA 强度",
  "Image edit": "图像编辑",
  "Inpaint · brush mask": "局部重绘 · 笔刷蒙版",
  "Reference image": "参考图",
  "PNG / JPEG / WebP · required": "PNG / JPEG / WebP · 必需",
  "Upload an image to start editing. The engine cover-fits it to the output canvas (same crop is applied to the mask).": "上传一张图片开始编辑。引擎会按覆盖方式适配输出画布（蒙版使用相同裁剪）。",
  "Upload a control image in the": "在下方",
  "section below, then paint": "区域上传控制图，然后在蒙版画布上",
  "on the mask canvas where pixels should be regenerated (black / untouched = keep). Both the control image and a painted mask are required.": "涂抹需要重新生成的区域（黑色 / 未触碰 = 保留）。控制图和蒙版都必填。",
  "Paint": "涂抹",
  "Erase (keep)": "擦除（保留）",
  "Brush": "笔刷",
  "Brush size": "笔刷大小",
  "Clear mask": "清除蒙版",
  "Paint all white": "全部涂白",
  "Remove image": "移除图片",
  "Denoising strength": "去噪强度",
  "Masking strength": "蒙版强度",
  "where the image should be regenerated. Untouched pixels follow the reference trajectory. With no mask the whole image is edited at the denoising strength.": "涂抹需要重新生成的位置。未触碰像素遵循参考轨迹。没有蒙版时，整张图按去噪强度编辑。",
  "= repaint, ": " = 重绘，",
  "= keep. This is the single-channel mask sent as ": " = 保留。这是作为 ",
  "; it must be painted before queueing an inpaint job.": " 发送的单通道蒙版；提交局部重绘任务前必须涂抹。",
  "Advanced edit": "高级编辑",
  "outpainting / LanPaint / RGBA": "外扩 / LanPaint / RGBA",
  "Unavailable:": "不可用：",
  "the loaded native library does not export": "当前加载的原生库未导出",
  "Ordinary image editing still works.": "普通图像编辑仍可用。",
  "Margins": "边距",
  "enlarge the output canvas": "扩大输出画布",
  "(width / height stay the final size); the reference is fitted into the remaining inner rectangle. Every margin must be a multiple of 32 px and leave at least a 32×32 source. LanPaint needs a painted mask and cannot be combined with margins.": "（宽 / 高仍是最终尺寸）；参考图会被适配到剩余内部矩形。每个边距必须是 32 px 的倍数，并至少保留 32×32 的源区域。LanPaint 需要涂抹蒙版，不能与边距同时使用。",
  "Top margin": "上边距",
  "Bottom margin": "下边距",
  "Left margin": "左边距",
  "Right margin": "右边距",
  "px · step 32": "px · 步长 32",
  "Model mode": "模型模式",
  "Masked denoising": "蒙版去噪",
  "Output channels": "输出通道",
  "RGB (default)": "RGB（默认）",
  "RGBA · generated alpha": "RGBA · 生成 alpha",
  "Identity references": "身份参考",
  "Wan2GP image_refs": "Wan2GP image_refs",
  "Upload 1–10 photos of the same person. The engine starts from noise and uses these as identity conditions, so wardrobe / pose / viewpoint can change freely. For scripted callers the API also accepts local PNG paths in": "上传同一人的 1–10 张照片。引擎从噪声开始，并将其作为身份条件，因此服装 / 姿势 / 视角可以自由变化。脚本调用方也可通过",
  "No identity references yet. Upload at least one photo.": "尚无身份参考图。请至少上传一张照片。",
  "Loaded:": "已加载：",
  "Lower encode cap reduces VAE memory for large reference photos; the visible output resolution is unchanged.": "降低编码上限可减少大参考图的 VAE 显存占用；可见输出分辨率不变。",
  "Checkpoint": "检查点",
  "ControlNet Union": "ControlNet Union",
  "Guide preprocessing": "引导图预处理",
  "Control type": "控制类型",
  "auto (follow control type)": "自动（跟随控制类型）",
  "canny": "canny",
  "scribble": "涂鸦",
  "pose": "姿态",
  "depth": "深度",
  "Range": "范围",
  "Identity weight": "身份权重",
  "Reference encode cap": "参考图编码上限",
  "Auto": "自动",
  "Clear": "清除",
  "Queue generation": "提交生成",
  "Status": "状态",
  "Progress": "进度",
  "SSE connecting…": "SSE 连接中…",
  "checking…": "检测中…",
  "loading…": "加载中…",
  "Jobs": "任务",
  "Jobs run strictly one at a time on the native engine. This console uses no Go process, no HTTP hop to a sidecar — only the C ABI via .NET.": "原生引擎严格一次只运行一个任务。本控制台不使用 Go 进程，也不通过 HTTP 转发给 sidecar —— 仅通过 .NET 调用 C ABI。",
  "No jobs yet. Submit a request on the left.": "尚无任务。请在左侧提交请求。",
  "Output": "输出",
  "Outputs": "输出",
  "No outputs yet.": "尚无输出。",
  "Open original": "打开原图",
  "Copy all": "全部复制",
  "Download everything": "全部下载",
  "Download required": "下载必需项",
  "Refresh": "刷新",
  "Pause": "暂停",
  "Resume": "继续",
  "Close ✕": "关闭 ✕",
  "Select all": "全选",
  "Copy JSON": "复制 JSON",
  "Preview merged JSON": "预览合并后的 JSON",
  "Configuration file — preview / apply": "配置文件 —— 预览 / 应用",
  "Apply to config file": "应用到配置文件",
  "Click “Preview merged JSON” to see the exact file that would be written.": "点击“预览合并后的 JSON”查看将要写入的确切文件。",
  "Click “Load guide” to fetch the Markdown manual.": "点击“加载指引”获取 Markdown 手册。",
  "Load guide": "加载指引",
  "Download .md": "下载 .md",
  "Manual test console": "手动测试控制台",
  "Generation request": "生成请求",
  "Paint the areas to regenerate": "涂抹需要重新生成的区域",
  "Output gallery": "输出图库",
  "Model downloads": "模型下载",
  "Preferred weight variant": "首选权重变体",
  "Restore the most recently deleted files": "恢复最近删除的文件",
  "Please enter a prompt.": "请输入提示词。",
  "Upload a reference image before queueing an edit.": "提交编辑任务前请上传参考图。",
  "Upload a control image before queueing a ControlNet / inpaint job.": "提交 ControlNet / 局部重绘任务前请上传控制图。",
  "Paint a mask (white = repaint) before queueing an inpaint job.": "提交局部重绘任务前请涂抹蒙版（白色 = 重绘）。",
  "Upload at least one identity reference before queueing the job.": "提交任务前请至少上传一张身份参考图。",
  "At most 10 identity references are allowed. Remove one first.": "最多允许 10 张身份参考图，请先移除一张。",
  "Control guide preprocessing is still running — please wait a moment.": "控制图引导预处理仍在进行 —— 请稍候。",
  "Load the guide first.": "请先加载指引。",
  "Manual download guide loaded.": "手动下载指引已加载。",
  "Nothing to restore in this session.": "本次会话中没有可恢复的内容。",
  "Select at least one output first.": "请先选择至少一个输出。",
  "Unknown error": "未知错误",
  "unknown error": "未知错误",
  "engine backend": "引擎后端",
  "reference backend (noise)": "参考后端（噪声）",
  "● engine unavailable": "● 引擎不可用",
  "● server unreachable": "● 服务器不可达",
  "● /api/models unavailable": "● /api/models 不可用",
  "● paused": "● 已暂停",
  " · paused": " · 已暂停",
  "Auto (memory profile)": "自动（内存配置）",
  "Restart the WebUI to apply.": "重启 WebUI 后生效。",
  "Depth Anything V2 ONNX model found": "已找到 Depth Anything V2 ONNX 模型",
  "Uses the built-in deterministic relative-depth proxy (no ONNX model configured)": "使用内置确定性相对深度代理（未配置 ONNX 模型）",
  "WanGP YOLOX-L + DWPose ONNX assets found": "已找到 WanGP YOLOX-L + DWPose ONNX 资源",
  "Requires QZI_PREPROCESS_DIR with pose/yolox_l.onnx and pose/dw-ll_ucoco_384.onnx": "需要 QZI_PREPROCESS_DIR，其中包含 pose/yolox_l.onnx 和 pose/dw-ll_ucoco_384.onnx",
  "Z-Image Union 2.x inpaint: control image + brush mask": "Z-Image Union 2.x 局部重绘：控制图 + 笔刷蒙版",
  "Identity conditions from 1-10 reference images (Wan2GP image_refs)": "来自 1–10 张参考图的身份条件（Wan2GP image_refs）",
  "Unavailable: the loaded native library has no Z-Image inpaint export": "不可用：当前加载的原生库没有 Z-Image 局部重绘导出",
  "Unavailable: the loaded native library has no identity-reference export": "不可用：当前加载的原生库没有身份参考导出",
  "Reference / mask / control image payload is too large (60 MiB limit). Use a smaller image.": "参考图 / 蒙版 / 控制图数据过大（限制 60 MiB），请使用更小的图片。",
  "Discard all .qzi-part / .qzi-etag temporary files? Completed weights are untouched.": "是否丢弃所有 .qzi-part / .qzi-etag 临时文件？已完成的权重不受影响。",
  "Qwen-Image 2.1": "Qwen-Image 2.1",
  "Qwen-Image 2.1 · image edit": "Qwen-Image 2.1 · 图像编辑",
  "Qwen-Image 2.1 · identity refs": "Qwen-Image 2.1 · 身份参考",
  "Z-Image": "Z-Image",
  "Z-Image · ControlNet Union": "Z-Image · ControlNet Union",
  "Z-Image · Inpaint (Union 2.x)": "Z-Image · 局部重绘（Union 2.x）",
  "int8 / quanto (recommended, smaller)": "int8 / quanto（推荐，体积更小）",
  "bf16 (full precision, larger)": "bf16（全精度，体积更大）",
  "default (single-variant assets)": "默认（单变体资源）",
  "canny edges (WanGP \"EV\")": "canny 边缘（WanGP \"EV\"）",
  "scribble (WanGP \"S\")": "涂鸦（WanGP \"S\"）",
  "gray (WanGP \"C\")": "灰度（WanGP \"C\"）",
  "depth (WanGP \"DV\")": "深度（WanGP \"DV\"）",
  "pose / DWPose (WanGP \"PV\")": "姿态 / DWPose（WanGP \"PV\"）",
  "raw (keep pixels, WanGP \"V\")": "原始（保留像素，WanGP \"V\"）",
  "1024 px": "1024 px",
  "32 px": "32 px",
  "0 (engine default 0.65)": "0（引擎默认 0.65）",
  "manual guide": "手动指引",
  "merged config JSON": "合并后的配置 JSON",
  "resumable curl command": "可续传的 curl 命令",
  "download URL": "下载地址",
  "target path": "目标路径",
  "ControlNet Union · guide preprocessing": "ControlNet Union · 引导图预处理",
  "Re-run preprocessing": "重新预处理",
  "Reset partials": "重置未完成项",
  "Undo delete": "撤销删除",
  "Delete": "删除",
  "ID": "ID",
  "Gray": "灰度",
  "Manual download — exact addresses, resumable commands &amp; config changes": "手动下载 —— 精确地址、可续传命令与配置修改",
  "bare file name · turbo &amp; base": "纯文件名 · turbo 与 base",
  "canny edges (WanGP &quot;EV&quot;)": "canny 边缘（WanGP \"EV\"）",
  "gray (WanGP &quot;C&quot;)": "灰度（WanGP \"C\"）",
  "Qwen-Image 2.1 · ControlNet Union": "Qwen-Image 2.1 · ControlNet Union",
  "Optional inpaint · brush mask": "可选局部重绘 · 笔刷蒙版",
  "hed": "hed",
  "lineart": "lineart",
  "mlsd": "mlsd",
  "grayscale": "grayscale",
  "0 (engine default 1.0)": "0（引擎默认 1.0）",
  "Unavailable: the loaded native library has no qwen21 control export": "不可用：当前加载的原生库没有 Qwen-Image 2.1 ControlNet 导出",
  "Qwen-Image 2.1 Fun ControlNet-Union: control image + optional inpaint mask": "Qwen-Image 2.1 Fun ControlNet-Union：控制图 + 可选局部重绘蒙版",
  "Upload a control image before queueing a Qwen-Image 2.1 ControlNet job.": "提交 Qwen-Image 2.1 ControlNet 任务前请上传控制图。"
}
};
const TRANSLATIONS = Object.entries(I18N.zh).sort((a, b) => b[0].length - a[0].length);

function detectLanguage() {
  const requested = new URLSearchParams(location.search).get('lang');
  if (requested === 'zh' || requested === 'en') return requested;
  try {
    const saved = localStorage.getItem('qzi_lang');
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {}
  const sysLang = (navigator.languages && navigator.languages[0]) || navigator.language || '';
  return /^zh\b/i.test(sysLang) ? 'zh' : 'en';
}

let lang = detectLanguage();
function L(value) {
  if (lang === 'en' || typeof value !== 'string') return value;
  let out = value;
  for (const [en, zh] of TRANSLATIONS) {
    if (out.includes(en)) out = out.split(en).join(zh);
  }
  return out;
}

function applyLanguage() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  $('btnLang').textContent = lang === 'zh' ? 'EN' : '中文';
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n');
    if (key) el.textContent = L(key);
  });
  document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
    const key = el.getAttribute('data-i18n-placeholder');
    if (key) el.placeholder = L(key);
  });
  document.querySelectorAll('[data-i18n-title]').forEach(el => {
    const key = el.getAttribute('data-i18n-title');
    if (key) el.title = L(key);
  });
  if (state.presets.length) renderPresets();
  if (state.jobs.size) renderJobs();
  if (state.outputs.length) renderGallery();
  if (state.models) renderModels();
  if (state.identityRefs.length) renderIdentityRefs();
  translateTextNodes(document.body);
}

function translateTextNodes(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
      const parent = node.parentElement;
      if (parent && (parent.closest('script') || parent.closest('style'))) return NodeFilter.FILTER_REJECT;
      return NodeFilter.FILTER_ACCEPT;
    }
  });
  const changes = [];
  let node;
  while ((node = walker.nextNode())) {
    const next = L(node.nodeValue);
    if (next !== node.nodeValue) changes.push([node, next]);
  }
  for (const [node, next] of changes) node.nodeValue = next;
}

function installI18nObserver() {
  const observer = new MutationObserver(() => translateTextNodes(document.body));
  observer.observe(document.body, { childList: true, subtree: true, characterData: true });
}

function toggleLanguage() {
  lang = lang === 'zh' ? 'en' : 'zh';
  try { localStorage.setItem('qzi_lang', lang); } catch {}
  applyLanguage();
}

const state = {
  presets: [],
  jobs: new Map(),
  outputs: [],
  selection: new Set(),
  lastDeleted: [],
  lightboxUrl: null,
  // Qwen-Image 2.1 edit state. Both are PNG data URLs produced by a canvas;
  // the server decodes them into planar rasters (no imaging dependency).
  referencePng: null,
  maskDirty: false,
  editingAvailable: true,
  // Fifth additive ABI v1 increment: identity references (Wan2GP image_refs).
  // PNG data URLs produced by canvas, so the server decoder stays unchanged.
  identityRefs: [],
  identityAvailable: true,
  // Third additive ABI v1 increment: outpainting / LanPaint / RGBA.
  advancedEditingAvailable: true,
  // Z-Image Turbo Fun ControlNet Union state. `controlSourcePng` is the raw
  // browser upload; `controlPng` is the guide produced by /api/preprocess and
  // is the only raster ever posted to /api/jobs. The native C ABI keeps its
  // raw-raster contract — estimation is an application-layer WebUI concern.
  controlSourcePng: null,
  controlSourceWidth: 0,
  controlSourceHeight: 0,
  controlPng: null,
  controlWidth: 0,
  controlHeight: 0,
  // Seventh additive ABI v1 increment: Z-Image LoRA adapters on plain t2i.
  // Eighth increment adds ControlNet / inpaint + LoRA. Health gates the LoRA
  // fields for the Z-Image family; Qwen-Image 2.1 LoRA has been part of the
  // base ABI since the first release.
  zimageLoraAvailable: false,
  zimageLoraControlAvailable: false,
  controlMeta: null,
  controlnetAvailable: true,
  preprocessCapabilities: null,
  preprocessTouched: false,
  preprocessing: false,
  // Fourth additive ABI v1 increment: Z-Image Union 2.x inpaint. It reuses
  // the control image above plus the shared brush mask canvas (white =
  // repaint, black = keep); no second image component is introduced.
  inpaintAvailable: true,
  // Ninth additive ABI v1 increment: Qwen-Image 2.1 Fun ControlNet-Union.
  // Reuses the control upload / type / scale fields above and, optionally,
  // the shared brush mask canvas; health gates the model option.
  qwen21ControlAvailable: true,
  controlScaleFamily: null,
  drawing: false,
  lastPoint: null,
  // Model weight downloads: /api/models is a snapshot polled while transfers
  // are active. Per-file variant overrides are kept out of the rebuilt DOM so
  // a progress refresh never resets an operator's quantisation choice.
  models: null,
  globalVariant: "int8",
  modelVariants: {},
  modelGroupsOpen: {},
  manualGuide: null,
  configPreview: null,
};

// modelFamily already covers the new mode: every non-qwen21 model (zimage,
// zimage-control and zimage-inpaint) is a Z-Image family request, so
// checkpoint / 16-px steps still apply and qwen21-only fields stay hidden.
const modelFamily = () => ($("model").value.startsWith("qwen21") ? "qwen21" : "zimage");
const isEditMode = () => $("model").value === "qwen21-edit";
const isIdentityMode = () => $("model").value === "qwen21-identity";
const isControlMode = () => $("model").value === "zimage-control";
const isInpaintMode = () => $("model").value === "zimage-inpaint";
// Ninth additive increment: Qwen-Image 2.1 Fun ControlNet-Union. It is a
// qwen21-family mode (32-px steps, tier / LoRA / negative prompt apply) that
// reuses the shared control upload fields.
const isQwenControlMode = () => $("model").value === "qwen21-control";
// Inpaint is a strict superset of ControlNet: it always carries a control
// image, so the control upload / type / scale fields are shared by both.
const isControlLike = () => isControlMode() || isInpaintMode();

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const text = await response.text();
  let body = null;
  try { body = text ? JSON.parse(text) : null; } catch { body = { error: text }; }
  if (!response.ok) {
    throw new Error(body?.detail ? `${body.error}: ${body.detail}` : (body?.error || `HTTP ${response.status}`));
  }
  return body;
}

function showToast(message) {
  $("toast-text").textContent = message;
  $("toast").hidden = false;
}
function hideToast() { $("toast").hidden = true; }

// ------------------------------------------------------------------ health

async function refreshHealth() {
  try {
    const h = await api("/api/health");
    const pill = $("health-pill");
    if (h.ok) {
      const reference = h.engine?.reference_backend === true;
      const backend = reference ? "reference backend (noise)" : (h.engine?.backend || "engine backend");
      pill.className = reference ? "pill pill-wait" : "pill pill-ok";
      pill.textContent = `● ${backend} · ${h.engine?.resident_model || "no model"}`;
      const mem = h.engine?.memory_profile;
      const vram = (h.engine?.free_vram_mib >= 0 && h.engine?.total_vram_mib > 0)
        ? ` · ${Math.round(h.engine.free_vram_mib / 1024)}/${Math.round(h.engine.total_vram_mib / 1024)} GB VRAM`
        : "";
      pill.textContent = `● ${backend} · ${h.engine?.resident_model || "no model"}${mem ? ` · ${mem}` : ""}${vram}`;
      pill.title = [
        `transport: ${h.transport}`,
        `config: ${h.config_path || "(defaults)"}`,
        `out_dir: ${h.out_dir}`,
        `model_dir: ${h.model_dir}`,
        `native: ${h.native_library || "(runtime default probe)"}`,
        `native_source: ${h.native_library_source || "unknown"}`,
        `served: ${h.engine?.served ?? 0}`,
        mem ? `memory profile: ${mem} (pool release ${h.engine.pool_release_mib} MiB, encode cap ${h.engine.reference_encode_cap} px)` : "",
      ].filter(Boolean).join("\n");
      // Low-VRAM profile selector (sixth additive increment).
      const memSelect = $("memory-profile");
      const lowVram = h.supports_low_vram === true;
      if (memSelect) {
        memSelect.hidden = !lowVram;
        if (lowVram && mem && memSelect.value !== mem) memSelect.value = mem;
      }
      // Seventh additive increment: Z-Image LoRA adapters on plain t2i.
      // Eighth increment: ControlNet / inpaint + LoRA. An older native
      // library still serves plain Z-Image, so hide the LoRA fields for the
      // Z-Image family instead of queueing a failing job.
      state.zimageLoraAvailable = h.supports_zimage_lora === true;
      state.zimageLoraControlAvailable = h.supports_zimage_lora_control === true;
      syncModelUI();
      $("backend-banner").hidden = !reference;
      // /api/preprocess advertises its operators and which WanGP ONNX
      // estimators are actually installed. It works without a native engine.
      state.preprocessCapabilities = h.preprocessing || null;
      syncPreprocessAvailability();
      // Editing is additive in ABI v1: an older native library simply has no
      // qzi_generate_qwen21_edit export. Do not offer a mode that would fail.
      state.editingAvailable = h.supports_image_editing === true;
      const editOption = document.querySelector('#model option[value="qwen21-edit"]');
      if (editOption) editOption.disabled = !state.editingAvailable;
      if (!state.editingAvailable && isEditMode()) {
        $("model").value = "qwen21";
        switchModel();
      }
      // Identity references are the fifth optional increment. Without the
      // qzi_generate_qwen21_identity_ref export the mode is hidden, so a job
      // never fails after being queued.
      state.identityAvailable = h.supports_identity_reference === true;
      const identityOption = document.querySelector('#model option[value="qwen21-identity"]');
      if (identityOption) {
        identityOption.disabled = !state.identityAvailable;
        identityOption.title = state.identityAvailable
          ? "Identity conditions from 1-10 reference images (Wan2GP image_refs)"
          : "Unavailable: the loaded native library has no identity-reference export";
      }
      if (!state.identityAvailable && isIdentityMode()) {
        $("model").value = "qwen21";
        switchModel();
      }
      // Advanced editing is a further optional increment: disable its controls
      // rather than queueing a job that the library cannot serve. Basic editing
      // remains available on libs that only export the second increment.
      state.advancedEditingAvailable = h.supports_advanced_editing === true;
      syncAdvancedControls();
      // ControlNet is additive in ABI v1 too: hide the mode when the loaded
      // library has no qzi_generate_zimage_control export, so a job never
      // silently degrades to text-to-image or the noise backend.
      state.controlnetAvailable = h.supports_controlnet === true;
      const controlOption = document.querySelector('#model option[value="zimage-control"]');
      if (controlOption) controlOption.disabled = !state.controlnetAvailable;
      if (!state.controlnetAvailable && isControlMode()) {
        $("model").value = "zimage";
        switchModel();
      }
      // Inpaint is the fourth additive increment: an older library has no
      // qzi_generate_zimage_inpaint export. Disable the option (and fall back
      // to plain zimage if it was selected) so no job is queued to fail.
      state.inpaintAvailable = h.supports_inpaint === true;
      const inpaintOption = document.querySelector('#model option[value="zimage-inpaint"]');
      if (inpaintOption) {
        inpaintOption.disabled = !state.inpaintAvailable;
        inpaintOption.title = state.inpaintAvailable
          ? "Z-Image Union 2.x inpaint: control image + brush mask"
          : "Unavailable: the loaded native library has no Z-Image inpaint export";
      }
      if (!state.inpaintAvailable && isInpaintMode()) {
        $("model").value = "zimage";
        switchModel();
      }
    } else {
      $("backend-banner").hidden = true;
      pill.className = "pill pill-bad";
      pill.textContent = "● engine unavailable";
      pill.title = h.error || "unknown error";
    }
  } catch (error) {
    $("health-pill").className = "pill pill-bad";
    $("health-pill").textContent = "● server unreachable";
    showToast(String(error.message || error));
  }
}

// ----------------------------------------------------------------- presets

async function refreshPresets() {
  try {
    state.presets = (await api("/api/presets")).presets || [];
    renderPresets();
  } catch (error) { showToast(String(error.message || error)); }
}

function renderPresets() {
  const family = modelFamily();
  const select = $("preset");
  select.innerHTML = '<option value="">Custom</option>';
  state.presets.forEach((preset, index) => {
    if (preset.model !== family) return;
    const option = document.createElement("option");
    option.value = String(state.presets.indexOf(preset));
    option.textContent = `${preset.label}${preset.model === "qwen21" ? ` · ${preset.tier || "turbo"}` : ""}`;
    option.dataset.index = String(index);
    select.appendChild(option);
  });
}

function applyPreset() {
  const raw = $("preset").value;
  if (raw === "") return;
  const preset = state.presets[Number(raw)];
  if (!preset) return;
  $("width").value = preset.width;
  $("height").value = preset.height;
  if (modelFamily() === "qwen21") {
    $("tier").value = preset.tier || "turbo";
    $("steps").value = preset.steps ?? 8;
    $("guidance").value = preset.guidance ?? 1;
    $("lora").value = preset.lora || "";
    $("lora-scale").value = preset.lora_scale ?? 1;
  } else {
    $("checkpoint").value = preset.checkpoint || "bf16";
    $("lora").value = preset.lora || "";
    $("lora-scale").value = preset.lora_scale ?? 1;
  }
  syncModelUI();
}

function markCustom() { $("preset").value = ""; }

// -------------------------------------------------------------- model rules

function syncModelUI() {
  const family = modelFamily();
  const edit = isEditMode();
  const identity = isIdentityMode();
  const inpaint = isInpaintMode();
  const step = family === "qwen21" ? 32 : 16;
  $("width").step = String(step);
  $("height").step = String(step);
  $("width").min = String(step);
  $("height").min = String(step);
  $("width-hint").textContent = `multiple of ${step}`;
  $("height-hint").textContent = `multiple of ${step}`;

  // "qwen21" fields are shared by t2i and edit; "qwen21-edit" adds the
  // reference/mask controls on top of them. "zimage-control" is a zimage
  // variant (so checkpoint / 16-px steps still apply) that adds the control
  // image, type and scale controls. "zimage-inpaint" reuses that control
  // block plus the shared brush mask canvas; qwen21-only sub-fields of the
  // edit block are hidden via their own data-only="qwen21-edit" markers.
  // "lora" is visible for Qwen-Image 2.1 (any mode) and for Z-Image when the
  // loaded native library exports the matching increment: plain t2i needs the
  // seventh (supports_zimage_lora), ControlNet / inpaint need the eighth
  // (supports_zimage_lora_control).
  const showLora = family === "qwen21" ||
    (family === "zimage" && (isControlLike()
      ? state.zimageLoraControlAvailable
      : state.zimageLoraAvailable));
  document.querySelectorAll("[data-only]").forEach((el) => {
    const only = el.getAttribute("data-only");
    el.hidden = only === "qwen21" ? family !== "qwen21"
      : only === "qwen21-edit" ? !edit
      : only === "qwen21-identity" ? !identity
      : only === "zimage" ? family !== "zimage"
      : only === "lora" ? !showLora
      : only === "zimage-control" ? !isControlLike()
      : only === "edit-or-inpaint" ? !(edit || inpaint)
      : only === "zimage-inpaint" ? !inpaint
      : false;
  });

  const isBase = family === "qwen21" && $("tier").value === "base";
  document.querySelectorAll("[data-requires='base']").forEach((el) => {
    el.querySelectorAll("input, select, textarea").forEach((input) => { input.disabled = !isBase; });
  });
  $("negative").disabled = !isBase;
  syncMaskControls();
  syncControlScaleHint();
  syncAdvancedControls();
  syncPreprocessDefaults();
  syncPreprocessSideHint();
}

function switchModel() {
  const step = modelFamily() === "qwen21" ? 32 : 16;
  ["width", "height"].forEach((id) => {
    const input = $(id);
    const value = Math.min(2048, Math.max(step, Number(input.value) || 1024));
    input.value = String(Math.round(value / step) * step);
  });
  renderPresets();
  $("preset").value = "";
  syncModelUI();
}

// ------------------------------------------------------------- image edits

/* The native decoder accepts 8-bit PNG, so re-encode every upload through a
 * canvas. That also gives us a single resolution for both the reference and
 * the painted mask, which the engine cover-fits with the SAME crop. */
function syncMaskControls() {
  const masking = $("masking-strength");
  if (!masking) return;
  masking.disabled = !state.maskDirty;
  $("masking-strength-hint").textContent = Number(masking.value).toFixed(2);
  $("strength-hint").textContent = Number($("strength").value).toFixed(2);
  $("brush-size-hint").textContent = `${$("brush-size").value} px`;
}

function clearMask() {
  const canvas = $("mask-canvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  state.maskDirty = false;
  syncMaskControls();
}

function fillMask() {
  const canvas = $("mask-canvas");
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.restore();
  state.maskDirty = true;
  syncMaskControls();
}

function removeReference() {
  state.referencePng = null;
  state.maskDirty = false;
  $("reference-file").value = "";
  $("reference-preview").removeAttribute("src");
  $("mask-editor").hidden = true;
  $("reference-empty").hidden = false;
  syncMaskControls();
}

async function loadReference(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();

    // Mirror qzi.c / QziRasterImage limits: <= 4096 per side and at most
    // 2048*2048 total pixels. Downscale before encoding so the server never
    // has to reject a perfectly good photo.
    const maxSide = 4096, maxPixels = 2048 * 2048;
    const nativeW = image.naturalWidth, nativeH = image.naturalHeight;
    const scale = Math.min(1, maxSide / nativeW, maxSide / nativeH,
                           Math.sqrt(maxPixels / (nativeW * nativeH)));
    const width = Math.max(1, Math.round(nativeW * scale));
    const height = Math.max(1, Math.round(nativeH * scale));

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").drawImage(image, 0, 0, width, height);
    state.referencePng = canvas.toDataURL("image/png");

    $("reference-preview").src = state.referencePng;
    const mask = $("mask-canvas");
    mask.width = width;
    mask.height = height;
    clearMask();
    $("reference-empty").hidden = true;
    $("mask-editor").hidden = false;
    showToast(`Reference loaded (${width}×${height}). Paint white to regenerate a region.`);
  } catch (error) {
    showToast(`Could not read the reference image: ${error.message || error}`);
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ------------------------------------------------------- identity references

/* Wan2GP-style identity_refs: up to 10 PNG data URLs. Re-encoding through a
 * canvas keeps browser JPEG / WebP uploads compatible with the server's
 * PNG-only decoder and applies the same raster limits as loadReference(). */
async function loadIdentityRefs(files) {
  const incoming = Array.from(files || []);
  if (!incoming.length) return;
  const room = 10 - state.identityRefs.length;
  if (room <= 0) {
    showToast("At most 10 identity references are allowed. Remove one first.");
    return;
  }
  const selected = incoming.slice(0, room);
  if (incoming.length > room) {
    showToast(`Only ${room} more reference(s) fit; the rest were ignored.`);
  }
  const added = [];
  try {
    for (const file of selected) {
      const url = URL.createObjectURL(file);
      try {
        const image = new Image();
        image.src = url;
        await image.decode();
        const maxSide = 4096, maxPixels = 2048 * 2048;
        const scale = Math.min(1, maxSide / image.naturalWidth,
          maxSide / image.naturalHeight,
          Math.sqrt(maxPixels / (image.naturalWidth * image.naturalHeight)));
        const width = Math.max(1, Math.round(image.naturalWidth * scale));
        const height = Math.max(1, Math.round(image.naturalHeight * scale));
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        canvas.getContext("2d").drawImage(image, 0, 0, width, height);
        added.push(canvas.toDataURL("image/png"));
      } finally {
        URL.revokeObjectURL(url);
      }
    }
  } catch (error) {
    showToast(`Could not read an identity reference: ${error.message || error}`);
    return;
  }
  state.identityRefs.push(...added);
  $("identity-file").value = "";
  renderIdentityRefs();
  showToast(`${added.length} identity reference(s) loaded · ${state.identityRefs.length}/10.`);
}

function renderIdentityRefs() {
  const gallery = $("identity-thumbs");
  if (!gallery) return;
  gallery.innerHTML = state.identityRefs.map((png, i) =>
    `<div class="identity-thumb"><img src="${png}" alt="Identity reference ${i + 1}">` +
    `<button class="btn btn-ghost btn-sm" type="button" data-identity-remove="${i}">×</button></div>`
  ).join("");
  $("identity-empty").hidden = state.identityRefs.length > 0;
  $("identity-count").textContent = `${state.identityRefs.length}/10`;
  $("identity-weight-hint").textContent = Number($("identity-weight").value).toFixed(0);
  const encodeSide = Number($("identity-encode-side").value);
  $("identity-encode-hint").textContent = encodeSide === 0 ? "Auto (memory profile)" : `${encodeSide} px`;
}

function strokeGeometry(event) {
  const canvas = $("mask-canvas");
  const rect = canvas.getBoundingClientRect();
  const ratio = canvas.width / rect.width;
  return {
    ctx: canvas.getContext("2d"),
    ratio,
    x: (event.clientX - rect.left) * ratio,
    y: (event.clientY - rect.top) * ratio,
    width: Number($("brush-size").value) * ratio,
  };
}

function prepareStroke(ctx, width) {
  const erasing = $("brush-mode").value === "erase";
  ctx.save();
  ctx.globalCompositeOperation = erasing ? "destination-out" : "source-over";
  ctx.strokeStyle = "#ffffff";
  ctx.fillStyle = "#ffffff";
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

function beginStroke(event) {
  if ($("mask-editor").hidden) return;
  event.preventDefault();
  const g = strokeGeometry(event);
  state.drawing = true;
  state.lastPoint = { x: g.x, y: g.y };
  $("mask-canvas").setPointerCapture(event.pointerId);
  prepareStroke(g.ctx, g.width);
  // A single click still paints a dot, not an invisible zero-length line.
  g.ctx.beginPath();
  g.ctx.arc(g.x, g.y, g.width / 2, 0, Math.PI * 2);
  g.ctx.fill();
  g.ctx.restore();
  state.maskDirty = true;
  syncMaskControls();
}

function moveStroke(event) {
  if (!state.drawing) return;
  event.preventDefault();
  const g = strokeGeometry(event);
  prepareStroke(g.ctx, g.width);
  g.ctx.beginPath();
  g.ctx.moveTo(state.lastPoint.x, state.lastPoint.y);
  g.ctx.lineTo(g.x, g.y);
  g.ctx.stroke();
  g.ctx.restore();
  state.lastPoint = { x: g.x, y: g.y };
}

function endStroke() {
  state.drawing = false;
  state.lastPoint = null;
}

// Transparent pixels decode to mask value 0 ("keep"); opaque white strokes
// decode to 255 ("regenerate"). Only send the mask once it has been painted.
function maskPng() {
  return state.maskDirty ? $("mask-canvas").toDataURL("image/png") : null;
}

// ------------------------------------------ Z-Image ControlNet Union

/* The native C ABI consumes a pre-formatted planar RGB control raster. The
 * WebUI — not the NuGet library — builds that raster: an ordinary photo is
 * re-encoded to 8-bit PNG by a canvas, POSTed to /api/preprocess, and the
 * returned guide is what /api/jobs receives. WanGP's pose / canny / depth /
 * scribble guide choices are therefore available without adding any imaging
 * dependency to the core package. */

function syncPreprocessDefaults() {
  if (state.preprocessTouched) return;
  const select = $("control-preprocess");
  if (!select) return;
  // Inpaint needs the photograph itself as its canvas (WanGP "V" / raw).
  // Standalone ControlNet defaults to a canny guide so an upload is never
  // silently consumed "as-is" any more.
  select.value = isInpaintMode() ? "raw" : "canny";
}

function syncPreprocessAvailability() {
  const learned = state.preprocessCapabilities?.learned;
  const pose = document.querySelector('#control-preprocess option[value="pose"]');
  if (pose) pose.title = learned?.learned_pose === true
    ? "WanGP YOLOX-L + DWPose ONNX assets found"
    : "Requires QZI_PREPROCESS_DIR with pose/yolox_l.onnx and pose/dw-ll_ucoco_384.onnx";
  const depth = document.querySelector('#control-preprocess option[value="depth"]');
  if (depth) depth.title = learned?.learned_depth === true
    ? "Depth Anything V2 ONNX model found"
    : "Uses the built-in deterministic relative-depth proxy (no ONNX model configured)";
}

function syncPreprocessSideHint() {
  $("control-preprocess-side-hint").textContent = `${$("control-preprocess-side").value} px`;
}

function setControlInfo(text) {
  const el = $("control-preprocess-info");
  if (!el) return;
  el.textContent = text || "";
  el.hidden = !text;
}

function renderControlPreview() {
  $("control-preview").src = state.controlPng;
  $("control-empty").hidden = true;
  $("control-editor").hidden = false;
  // Inpaint reuses the qwen21-edit brush mask canvas verbatim: the guide is
  // its backdrop and sets the mask resolution. Only reset the painted mask
  // when that resolution actually changed (e.g. re-running with a new
  // max-side), so changing canny -> scribble does not erase brush work.
  if (isInpaintMode()) {
    const mask = $("mask-canvas");
    if (mask.width !== state.controlWidth || mask.height !== state.controlHeight) {
      mask.width = state.controlWidth;
      mask.height = state.controlHeight;
      clearMask();
    }
    $("reference-preview").src = state.controlPng;
    $("mask-editor").hidden = false;
  }
}

async function runPreprocess() {
  if (!state.controlSourcePng || state.preprocessing) return;
  const mode = $("control-preprocess").value;
  const button = $("control-reprocess");
  state.preprocessing = true;
  if (button) button.disabled = true;
  setControlInfo(`Building ${mode} control guide…`);
  try {
    const result = await api("/api/preprocess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: state.controlSourcePng,
        mode,
        control_type: $("control-type").value,
        max_side: Number($("control-preprocess-side").value),
      }),
    });
    state.controlPng = result.control_image;
    state.controlWidth = result.width;
    state.controlHeight = result.height;
    state.controlMeta = result;
    // Keep the descriptive control_type in step with the guide actually
    // produced (posing a canny map as "auto" would mislead the Union
    // weights). "raw" has no dedicated canonical type, so an explicit
    // "auto" selection is left alone — that is the inpaint default.
    if (result.control_type && !(result.control_type === "raw" && $("control-type").value === "auto"))
      $("control-type").value = result.control_type;
    renderControlPreview();
    const provider = result.learned ? `${result.provider} (ONNX)` : result.provider;
    setControlInfo(`Guide: ${result.mode} · ${result.width}×${result.height} · ${provider}` +
      (result.warning ? ` — ${result.warning}` : ""));
    showToast(`Control guide ready (${result.width}×${result.height}) · ${result.mode} via ${provider}.`);
  } catch (error) {
    // A failed estimator must never leave the form unusable. Fall back to
    // the raw upload; the API error for `pose` already names the missing
    // asset directory, so the operator knows exactly what to configure.
    state.controlPng = state.controlSourcePng;
    state.controlWidth = state.controlSourceWidth;
    state.controlHeight = state.controlSourceHeight;
    state.controlMeta = null;
    $("control-type").value = "raw";
    renderControlPreview();
    const message = String(error.message || error);
    setControlInfo(`Preprocessing failed: ${message}. Using the uploaded image as a raw guide.`);
    showToast(message);
  } finally {
    state.preprocessing = false;
    if (button) button.disabled = false;
  }
}

async function loadControlImage(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const maxSide = 4096, maxPixels = 2048 * 2048;
    const nativeW = image.naturalWidth, nativeH = image.naturalHeight;
    const scale = Math.min(1, maxSide / nativeW, maxSide / nativeH,
                           Math.sqrt(maxPixels / (nativeW * nativeH)));
    const width = Math.max(1, Math.round(nativeW * scale));
    const height = Math.max(1, Math.round(nativeH * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").drawImage(image, 0, 0, width, height);
    state.controlSourcePng = canvas.toDataURL("image/png");
    state.controlSourceWidth = width;
    state.controlSourceHeight = height;
    state.controlPng = state.controlSourcePng;
    state.controlWidth = width;
    state.controlHeight = height;
    renderControlPreview();
    await runPreprocess();
  } catch (error) {
    showToast(`Could not read the control image: ${error.message || error}`);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function removeControlImage() {
  state.controlSourcePng = null;
  state.controlSourceWidth = 0;
  state.controlSourceHeight = 0;
  state.controlPng = null;
  state.controlWidth = 0;
  state.controlHeight = 0;
  state.controlMeta = null;
  $("control-file").value = "";
  $("control-preview").removeAttribute("src");
  $("control-editor").hidden = true;
  $("control-empty").hidden = false;
  setControlInfo(null);
  if (isInpaintMode()) {
    clearMask();
    $("reference-preview").removeAttribute("src");
    $("mask-editor").hidden = true;
  }
}

function syncControlScaleHint() {
  const slider = $("control-scale");
  if (!slider) return;
  const value = Number(slider.value);
  $("control-scale-hint").textContent = value === 0 ? "0 (engine default 0.65)" : value.toFixed(2);
}

// --------------------------------------------------------------------- form

// Advanced editing is additive: when the loaded library lacks the third
// increment, disable its controls and keep ordinary editing usable.
function syncAdvancedControls() {
  const available = state.advancedEditingAvailable;
  document.querySelectorAll("#advanced-edit input, #advanced-edit select").forEach((el) => {
    el.disabled = !available;
  });
  $("advanced-unavailable").hidden = available;
}

// Only send the advanced envelope when at least one knob differs from the
// default. Otherwise the request stays a plain qwen21-edit job (second
// increment), which works on older native libraries too.
function advancedEditFields() {
  if (!state.advancedEditingAvailable) return null;
  const margin = (id) => Number($(id).value) || 0;
  const top = margin("margin-top");
  const bottom = margin("margin-bottom");
  const left = margin("margin-left");
  const right = margin("margin-right");
  const mode = Number($("model-mode").value) || 0;
  const rgba = Number($("rgba").value) || 0;
  if (top === 0 && bottom === 0 && left === 0 && right === 0 && mode === 0 && rgba === 0) {
    return null;
  }
  return {
    margin_top: top,
    margin_bottom: bottom,
    margin_left: left,
    margin_right: right,
    model_mode: mode,
    rgba,
  };
}

function buildRequestBody() {
  const model = $("model").value;
  const family = modelFamily();
  const body = {
    model,
    prompt: $("prompt").value.trim(),
    width: Number($("width").value),
    height: Number($("height").value),
    seed: Number($("seed").value),
    client: "webui",
  };
  if (family === "qwen21") {
    body.tier = $("tier").value;
    // LoRA is valid on both tiers in the library / C ABI; only the sampler
    // controls and negative prompt are base-only.
    const lora = $("lora").value.trim();
    if (lora) {
      body.lora = lora;
      body.lora_scale = Number($("lora-scale").value);
    }
    if (body.tier === "base") {
      body.steps = Number($("steps").value);
      body.guidance = Number($("guidance").value);
      const negative = $("negative").value.trim();
      if (negative) body.negative_prompt = negative;
    }
  } else {
    body.checkpoint = $("checkpoint").value;
    // Plain Z-Image text-to-image needs the seventh ABI increment; ControlNet
    // / inpaint need the eighth (combined LoRA + hint). Only send the adapter
    // when the loaded library advertises the matching capability.
    const loraAllowed = isControlLike()
      ? state.zimageLoraControlAvailable
      : state.zimageLoraAvailable;
    if (loraAllowed) {
      const lora = $("lora").value.trim();
      if (lora) {
        body.lora = lora;
        body.lora_scale = Number($("lora-scale").value);
      }
    }
  }
  if (isIdentityMode()) {
    body.identity_refs = state.identityRefs.slice();
    body.identity_ref_weight = Number($("identity-weight").value);
    const encodeSide = Number($("identity-encode-side").value);
    if (encodeSide >= 16) {
      body.reference_encode_max_side = encodeSide;
    }
  }
  if (isEditMode()) {
    body.reference_image = state.referencePng;
    body.strength = Number($("strength").value);
    const mask = maskPng();
    if (mask) {
      body.mask_image = mask;
      // masking_strength would be silently dropped without a mask, so the
      // mapper rejects that combination. Only send both together.
      body.masking_strength = Number($("masking-strength").value);
    }
    const advanced = advancedEditFields();
    if (advanced) Object.assign(body, advanced);
  }
  if (isControlLike()) {
    body.control_image = state.controlPng;
    body.control_type = $("control-type").value;
    body.control_scale = Number($("control-scale").value);
    // Inpaint carries the same control fields plus the single-channel brush
    // mask (white = repaint, black = keep). submit() guarantees a painted
    // mask so the mapper never sees a missing mask_image on this path.
    if (isInpaintMode()) {
      body.mask_image = maskPng();
    }
  }
  return body;
}

async function submit() {
  if (!$("prompt").value.trim()) {
    showToast("Please enter a prompt.");
    $("prompt").focus();
    return;
  }
  if (isIdentityMode() && state.identityRefs.length === 0) {
    showToast("Upload at least one identity reference before queueing the job.");
    $("identity-file").focus();
    return;
  }
  if (isEditMode() && !state.referencePng) {
    showToast("Upload a reference image before queueing an edit.");
    $("reference-file").focus();
    return;
  }
  if (isControlLike() && !state.controlPng) {
    showToast("Upload a control image before queueing a ControlNet / inpaint job.");
    $("control-file").focus();
    return;
  }
  if (isControlLike() && state.preprocessing) {
    showToast("Control guide preprocessing is still running — please wait a moment.");
    return;
  }
  if (isInpaintMode() && !maskPng()) {
    showToast("Paint a mask (white = repaint) before queueing an inpaint job.");
    return;
  }
  const payload = JSON.stringify(buildRequestBody());
  // The API caps the body at 64 MiB. Base64 inflates by ~4/3, so a very large
  // photo plus mask / control image can exceed it; say so before it is wasted.
  if (payload.length > 60 * 1024 * 1024) {
    showToast("Reference / mask / control image payload is too large (60 MiB limit). Use a smaller image.");
    return;
  }
  const button = $("generate");
  button.disabled = true;
  try {
    const job = await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: payload,
    });
    state.jobs.set(job.id, job);
    renderJobs();
    await refreshOutputs();
  } catch (error) {
    showToast(String(error.message || error));
  } finally {
    button.disabled = false;
  }
}

// --------------------------------------------------------------------- jobs

async function refreshJobs() {
  try {
    const body = await api("/api/jobs");
    state.jobs.clear();
    (body.jobs || []).forEach((job) => state.jobs.set(job.id, job));
    renderJobs();
  } catch (error) { showToast(String(error.message || error)); }
}

function renderJobs() {
  const tbody = $("job-rows");
  const jobs = [...state.jobs.values()].sort((a, b) => b.id - a.id);
  $("jobs-empty").hidden = jobs.length > 0;
  tbody.innerHTML = jobs.map((job) => {
    const terminal = ["done", "error", "cancelled"].includes(job.state);
    const fraction = Math.round((job.progress_fraction || 0) * 100);
    const phase = job.phase ? `${job.phase} ${job.progress_completed}/${job.progress_total}` : "—";
    const output = job.output_url
      ? `<a class="link" href="${escapeHtml(job.output_url)}" target="_blank" rel="noopener">PNG (${job.output_length ?? 0} B)</a>`
      : (job.error ? `<span class="error-text" title="${escapeHtml(job.error)}">${escapeHtml(job.error)}</span>` : "—");
    const editBadge = job.edit
      ? `<span class="job-edit-badge">edit${job.has_mask ? " · mask" : ""}</span>`
      : "";
    const identityBadge = job.identity_ref
      ? `<span class="job-edit-badge">identity · ${job.identity_ref_count}</span>`
      : "";
    const advancedBadge = job.advanced_edit
      ? `<span class="job-edit-badge">adv${job.outpaint ? " · outpaint" : ""}${job.rgba ? " · rgba" : ""}</span>`
      : "";
    // Inpaint is a superset of ControlNet: show one inpaint badge (including
    // the has_mask flag) instead of a redundant separate control badge.
    const controlBadge = job.control && !job.inpaint
      ? `<span class="job-control-badge">control</span>`
      : "";
    const inpaintBadge = job.inpaint
      ? `<span class="job-edit-badge">inpaint${job.has_mask ? " · mask" : ""}</span>`
      : "";
    const actions = [];
    if (!terminal) actions.push(`<button class="btn btn-ghost btn-sm" data-action="cancel" data-id="${job.id}">Cancel</button>`);
    else actions.push(`<button class="btn btn-ghost btn-sm" data-action="retry" data-id="${job.id}">Retry</button>`);
    return `<tr>
      <td>#${job.id}${job.retry_of ? `<div class="hint">↻ #${job.retry_of}</div>` : ""}</td>
      <td>${escapeHtml(job.model)}${editBadge}${identityBadge}${advancedBadge}${controlBadge}${inpaintBadge}<div class="job-prompt" title="${escapeHtml(job.prompt)}">${escapeHtml(job.prompt)}</div></td>
      <td><span class="state state-${escapeHtml(job.state)}">${escapeHtml(job.state)}</span></td>
      <td class="progress-cell">
        <div class="progress-track"><div class="progress-fill" style="width:${job.state === "done" ? 100 : fraction}%"></div></div>
        <div class="progress-text">${terminal ? `${Math.round(job.elapsed_ms || 0)} ms` : escapeHtml(phase)}</div>
      </td>
      <td>${output}</td>
      <td><div class="row-actions">${actions.join("")}</div></td>
    </tr>`;
  }).join("");
}

async function jobAction(event) {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const { action, id } = button.dataset;
  try {
    const job = await api(`/api/jobs/${id}/${action}`, { method: "POST" });
    state.jobs.set(job.id, job);
    renderJobs();
  } catch (error) { showToast(String(error.message || error)); }
}

function connectEvents() {
  if (typeof EventSource === "undefined") {
    $("sse-pill").textContent = "SSE unsupported · polling";
    $("sse-pill").className = "pill pill-wait";
    return;
  }
  const source = new EventSource("/api/events");
  source.onopen = () => {
    $("sse-pill").textContent = "● live";
    $("sse-pill").className = "pill pill-ok";
  };
  source.onerror = (event) => {
    // A named "error" event from the server carries a JSON payload; a plain
    // connection error does not.
    if (event?.data) {
      try { showToast(JSON.parse(event.data).error || "engine error"); } catch { /* ignore */ }
      return;
    }
    $("sse-pill").textContent = "SSE reconnecting…";
    $("sse-pill").className = "pill pill-wait";
  };
  source.addEventListener("error", (event) => {
    if (!event.data) return;
    try {
      const body = JSON.parse(event.data);
      showToast(body.detail ? `${body.error}: ${body.detail}` : body.error);
    } catch { /* ignore */ }
  });
  source.addEventListener("job", (event) => {
    const job = JSON.parse(event.data);
    const wasTerminal = state.jobs.get(job.id)?.state;
    state.jobs.set(job.id, job);
    renderJobs();
    if (["done", "error", "cancelled"].includes(job.state) && wasTerminal !== job.state) refreshOutputs();
  });
  source.addEventListener("progress", (event) => {
    const progress = JSON.parse(event.data);
    const job = state.jobs.get(progress.job_id);
    if (!job) return;
    job.phase = progress.phase;
    job.progress_completed = progress.completed;
    job.progress_total = progress.total;
    job.progress_fraction = progress.fraction;
    renderJobs();
  });
}

// ------------------------------------------------------------------ outputs

async function refreshOutputs() {
  try {
    state.outputs = (await api("/api/outputs")).outputs || [];
    const valid = new Set(state.outputs.map((o) => o.name));
    [...state.selection].forEach((name) => { if (!valid.has(name)) state.selection.delete(name); });
    renderGallery();
  } catch (error) { showToast(String(error.message || error)); }
}

function renderGallery() {
  const gallery = $("gallery");
  $("gallery-empty").hidden = state.outputs.length > 0;
  gallery.innerHTML = state.outputs.map((output) => `
    <div class="tile ${state.selection.has(output.name) ? "selected" : ""}" data-name="${escapeHtml(output.name)}">
      <input type="checkbox" data-role="select" ${state.selection.has(output.name) ? "checked" : ""} aria-label="Select ${escapeHtml(output.name)}">
      <img src="${escapeHtml(output.url)}" alt="${escapeHtml(output.name)}" loading="lazy" data-role="preview">
      <div class="tile-meta">${escapeHtml(output.name)} · ${Math.round(output.size / 1024)} KB</div>
    </div>`).join("");
}

function onGalleryClick(event) {
  const tile = event.target.closest(".tile");
  if (!tile) return;
  const name = tile.dataset.name;
  const role = event.target.dataset.role;
  if (role === "select" || event.target.tagName === "INPUT") {
    if (event.target.checked) state.selection.add(name);
    else state.selection.delete(name);
    tile.classList.toggle("selected", event.target.checked);
    return;
  }
  const output = state.outputs.find((o) => o.name === name);
  if (!output) return;
  $("lightbox-image").src = output.url;
  $("lightbox-name").textContent = `${output.name} · ${Math.round(output.size / 1024)} KB`;
  state.lightboxUrl = output.url;
  $("lightbox").hidden = false;
}

function closeLightbox() {
  $("lightbox").hidden = true;
  $("lightbox-image").src = "";
  state.lightboxUrl = null;
}

async function deleteOutputs() {
  const names = [...state.selection];
  if (names.length === 0) { showToast("Select at least one output first."); return; }
  try {
    const body = await api("/api/outputs", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names }),
    });
    state.lastDeleted = body.deleted || [];
    state.selection.clear();
    if ((body.failed || []).length) showToast(`${body.failed.length} file(s) could not be deleted.`);
    await refreshOutputs();
  } catch (error) { showToast(String(error.message || error)); }
}

async function restoreOutputs() {
  if (state.lastDeleted.length === 0) { showToast("Nothing to restore in this session."); return; }
  try {
    const body = await api("/api/outputs/restore", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ names: state.lastDeleted }),
    });
    state.lastDeleted = [];
    if ((body.failed || []).length) showToast(`${body.failed.length} file(s) could not be restored.`);
    await refreshOutputs();
  } catch (error) { showToast(String(error.message || error)); }
}

async function unloadEngine() {
  try {
    await api("/api/unload", { method: "POST" });
    await refreshHealth();
  } catch (error) { showToast(String(error.message || error)); }
}

// Low-VRAM / memory profile (sixth additive increment). A control-plane POST;
// the server returns the resolved plan, which refreshHealth then reflects in
// the pill. On failure we restore the selector from health rather than leaving
// a value the engine never accepted.
async function changeMemoryProfile(event) {
  const profile = event.target.value;
  try {
    await api("/api/memory-profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile }),
    });
    await refreshHealth();
  } catch (error) {
    showToast(String(error.message || error));
    await refreshHealth();
  }
}

// ------------------------------------------------------- model downloads

/* The weight catalogue is served by /api/models. It is entirely read-only
 * until the operator presses a button: the browser sends file ids / variant
 * ids / control actions only, never URLs or destination paths. Progress is
 * polled instead of streamed so a refresh, a proxy or a reconnect can never
 * lose a transfer (the server keeps .qzi-part files across restarts). */

function formatBytes(value) {
  const n = Number(value) || 0;
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

function formatSpeed(bps) {
  const n = Number(bps) || 0;
  return n > 0 ? `${(n / 1024 ** 2).toFixed(1)} MB/s` : "—";
}

function copyText(text, label) {
  if (!text) { showToast(`Nothing to copy for ${label}.`); return; }
  const fallback = () => {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch { /* unsupported */ }
    area.remove();
    showToast(ok ? `${label} copied.` : `Could not copy ${label}; select the text manually.`);
  };
  if (navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text)
      .then(() => showToast(`${label} copied.`))
      .catch(fallback);
  } else fallback();
}

function findModelFile(id) {
  for (const group of state.models?.groups || []) {
    const found = group.files.find((f) => f.id === id);
    if (found) return found;
  }
  return null;
}

function selectedVariant(file) {
  if (!file?.variants?.length) return null;
  const wanted = state.modelVariants[file.id] || state.globalVariant;
  return file.variants.find((v) => v.id === wanted)
      || file.variants.find((v) => v.recommended)
      || file.variants[0];
}

function modelsActive(snapshot) {
  if (!snapshot) return false;
  if (snapshot.paused || snapshot.queue_length > 0) return true;
  return snapshot.groups.some((g) => g.files.some((f) =>
    ["downloading", "queued", "paused"].includes(f.status)));
}

async function refreshModels(showErrors = true) {
  try {
    state.models = await api("/api/models");
    renderModels();
  } catch (error) {
    $("models-pill").className = "pill pill-bad";
    $("models-pill").textContent = "● /api/models unavailable";
    if (showErrors) showToast(String(error.message || error));
  }
}

function renderModels() {
  const snapshot = state.models;
  if (!snapshot) return;
  // Rebuilding the group DOM every 1.2 s is fine for progress, but must not
  // steal focus from an open <select> or a checkbox the operator is using.
  const focused = document.activeElement;
  const container = $("models-groups");
  if (focused && container.contains(focused) && /^(SELECT|INPUT|TEXTAREA)$/.test(focused.tagName)) return;

  const allFiles = snapshot.groups.flatMap((g) => g.files);
  const installed = allFiles.filter((f) => f.status === "installed").length;
  const downloading = allFiles.filter((f) => f.status === "downloading").length;
  const pill = $("models-pill");
  pill.className = snapshot.paused ? "pill pill-wait"
    : downloading ? "pill pill-ok" : "pill pill-ok";
  pill.textContent = snapshot.paused ? "● paused"
    : downloading ? `● downloading ${downloading}`
    : `● ${installed}/${allFiles.length} installed`;
  $("models-summary").textContent =
    `${formatBytes(snapshot.installed_bytes)} / ${formatBytes(snapshot.total_bytes)} · ` +
    `mirror ${snapshot.mirror || "none"} · queue ${snapshot.queue_length}`;
  $("config-target-path").textContent = snapshot.config_target_path || "QwenZImage.config.json";
  $("config-platform-name").textContent = snapshot.config_platform || "platform";
  $("models-pause").disabled = snapshot.paused === true;
  $("models-resume").disabled = snapshot.paused !== true;

  container.innerHTML = snapshot.groups.map((group) => {
    const open = state.modelGroupsOpen[group.id] !== false;
    const groupInstalled = group.files.filter((f) => f.status === "installed").length;
    return `<details class="model-group" data-group="${escapeHtml(group.id)}" ${open ? "open" : ""}>
      <summary data-group="${escapeHtml(group.id)}">
        ${escapeHtml(group.name)}
        <span class="model-tag ${group.optional ? "optional" : "required"}">${group.optional ? "optional" : "core"}</span>
        <span class="model-group-head-meta">${groupInstalled}/${group.files.length} installed · ${escapeHtml(group.config_key)}</span>
      </summary>
      <div class="model-group-body">
        <p class="model-group-path">
          <code>${escapeHtml(group.config_key)}</code> → <code>${escapeHtml(group.resolved_path)}</code>
          · ${escapeHtml(group.path_source)}${group.configured ? "" : " · <strong>not configured</strong>"}
          · env <code>${escapeHtml(group.environment_variable)}</code>
        </p>
        <p class="model-file-desc">${escapeHtml(group.description)}</p>
        ${group.note ? `<p class="model-file-note">${escapeHtml(group.note)}</p>` : ""}
        ${group.files.map((file) => renderModelFile(file)).join("")}
      </div>
    </details>`;
  }).join("");
}

function renderModelFile(file) {
  const variant = selectedVariant(file);
  const total = Number(file.total_bytes) || 0;
  const done = Number(file.downloaded_bytes) || 0;
  const pct = total > 0 ? Math.min(100, Math.max(0, (done / total) * 100)) : 0;
  const showProgress = ["downloading", "queued", "paused", "partial"].includes(file.status);
  const busy = ["downloading", "queued"].includes(file.status);
  return `<div class="model-file" data-file="${escapeHtml(file.id)}">
    <div class="model-file-top">
      <span class="model-file-name">${escapeHtml(file.name)}</span>
      <span class="model-tag ${file.required ? "required" : "optional"}">${file.required ? "required" : "optional"}</span>
      <span class="model-status ${escapeHtml(file.status)}">${escapeHtml(file.status)}</span>
      <span class="hint">${escapeHtml(file.id)} · ${formatBytes(file.installed_bytes)} installed</span>
      <div class="model-file-actions" style="margin-left:auto">
        <select data-model-action="variant" data-file="${escapeHtml(file.id)}" aria-label="Variant for ${escapeHtml(file.name)}">
          ${(file.variants || []).map((v) => `<option value="${escapeHtml(v.id)}" ${v.id === variant?.id ? "selected" : ""}>${escapeHtml(v.label)}</option>`).join("")}
        </select>
        <button class="btn btn-primary btn-sm" data-model-action="download" data-file="${escapeHtml(file.id)}" ${busy ? "disabled" : ""} type="button">Download</button>
        <button class="btn btn-ghost btn-sm" data-model-action="reset" data-file="${escapeHtml(file.id)}" type="button">Reset</button>
      </div>
    </div>
    <div class="model-file-desc">${escapeHtml(file.description)}</div>
    ${file.note ? `<div class="model-file-note">${escapeHtml(file.note)}</div>` : ""}
    ${file.error ? `<div class="model-error">${escapeHtml(file.error)}</div>` : ""}
    ${showProgress ? `<div class="model-progress">
      <div class="progress-track"><div class="progress-fill" style="width:${pct.toFixed(1)}%"></div></div>
      <div class="model-progress-text">${formatBytes(done)} / ${formatBytes(total)} (${pct.toFixed(1)}%) · resume from ${formatBytes(file.resume_from)} · ${formatSpeed(file.speed_bps)}</div>
    </div>` : ""}
    <div class="model-target">Target: <code>${escapeHtml(file.target_path)}</code>
      <button class="btn btn-ghost btn-sm" data-model-action="copy-path" data-file="${escapeHtml(file.id)}" type="button">Copy path</button>
    </div>
    ${(file.variants || []).map((v) => `<div class="model-variant-row">
      <span class="model-variant-label">${escapeHtml(v.label)}${v.recommended ? " ★" : ""}</span>
      <a class="model-url" href="${escapeHtml(v.url)}" target="_blank" rel="noopener">${escapeHtml(v.url)}</a>
      <button class="btn btn-ghost btn-sm" data-model-action="copy-url" data-file="${escapeHtml(file.id)}" data-variant="${escapeHtml(v.id)}" type="button">Copy URL</button>
      ${v.source_url && v.source_url !== v.url ? `<div class="model-source-url">WanGP source: <code>${escapeHtml(v.source_url)}</code></div>` : ""}
    </div>`).join("")}
    ${variant ? `<pre class="models-pre model-command">${escapeHtml(variant.curl_command)}</pre>
      <div class="model-file-actions">
        <button class="btn btn-ghost btn-sm" data-model-action="copy-curl" data-file="${escapeHtml(file.id)}" type="button">Copy resumable curl command</button>
        <span class="hint">${formatBytes(variant.size)} → <code>${escapeHtml(variant.target_path)}</code></span>
      </div>` : ""}
  </div>`;
}

function downloadPayload(extra = {}) {
  return Object.assign({
    variant: $("models-variant-select").value,
    force: $("models-force").checked,
  }, extra);
}

async function postModelsDownload(payload) {
  try {
    const result = await api("/api/models/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    showToast(`Queued ${result.queued} download(s)` +
      (result.skipped?.length ? ` · skipped ${result.skipped.length} already present` : "") +
      (result.note ? ` · ${result.note}` : ""));
    await refreshModels(false);
  } catch (error) { showToast(String(error.message || error)); }
}

async function postModelsControl(payload) {
  try {
    const result = await api("/api/models/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    showToast(`${result.action}: ${result.reset} partial(s) cleared · queue ${result.queue_length}` +
      (result.paused ? " · paused" : ""));
    await refreshModels(false);
  } catch (error) { showToast(String(error.message || error)); }
}

async function onModelsAction(event) {
  const el = event.target.closest("[data-model-action]");
  if (!el || el.tagName === "SELECT") return;
  const action = el.dataset.modelAction;
  const fileId = el.dataset.file;
  const file = findModelFile(fileId);
  if (!file) return;
  const variant = selectedVariant(file);
  if (action === "download") {
    await postModelsDownload(downloadPayload({ files: [fileId], variant: variant?.id }));
  } else if (action === "reset") {
    await postModelsControl({ action: "reset", file: fileId });
  } else if (action === "copy-path") {
    copyText(file.target_path, "target path");
  } else if (action === "copy-url") {
    const v = file.variants.find((x) => x.id === el.dataset.variant);
    copyText(v?.url, "download URL");
  } else if (action === "copy-curl") {
    copyText(variant?.curl_command, "resumable curl command");
  }
}

function onModelsVariantChange(event) {
  const el = event.target.closest("select[data-model-action='variant']");
  if (!el) return;
  state.modelVariants[el.dataset.file] = el.value;
  renderModels();
}

async function loadManualGuide() {
  try {
    const response = await fetch("/api/models/manual");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.manualGuide = await response.text();
    $("manual-content").textContent = state.manualGuide;
    showToast("Manual download guide loaded.");
  } catch (error) { showToast(String(error.message || error)); }
}

function downloadManualGuide() {
  const text = state.manualGuide;
  if (!text) { showToast("Load the guide first."); return; }
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "QwenZImage-models.md";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderConfigStatus(result) {
  const overrides = (result.active_overrides || []);
  $("config-status").textContent = result.message +
    (overrides.length ? ` Active overrides: ${overrides.join("; ")}.` : "") +
    (result.backup_path ? ` Backup: ${result.backup_path}.` : "") +
    " Restart the WebUI to apply.";
}

async function previewConfig() {
  try {
    state.configPreview = await api("/api/models/config");
    $("config-content").textContent = state.configPreview.merged_json || "";
    renderConfigStatus(state.configPreview);
  } catch (error) { showToast(String(error.message || error)); }
}

async function applyConfig() {
  const target = state.models?.config_target_path || "QwenZImage.config.json";
  if (!confirm(`Merge the six resolved model directories into the ${state.models?.config_platform || "platform"} section of\n${target}?\n\nA timestamped backup is made first, and the WebUI must be restarted afterwards.`)) return;
  try {
    const result = await api("/api/models/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ apply: true }),
    });
    state.configPreview = result;
    $("config-content").textContent = result.merged_json || "";
    renderConfigStatus(result);
    showToast(`Config updated (backup: ${result.backup_path || "new file"}). Restart the WebUI.`);
    await refreshModels(false);
  } catch (error) { showToast(String(error.message || error)); }
}

// Fast polling while a transfer is active, slow polling otherwise. Skipping
// hidden tabs keeps a long download from burning CPU in a background window.
async function modelsPollLoop() {
  if (!document.hidden) await refreshModels(false);
  setTimeout(modelsPollLoop, modelsActive(state.models) ? 1200 : 12000);
}

// ------------------------------------------------------------------- wiring

function wire() {
  applyLanguage();
  $("btnLang").addEventListener("click", toggleLanguage);
  $("model").addEventListener("change", switchModel);
  $("preset").addEventListener("change", applyPreset);
  ["width", "height", "seed", "steps", "guidance", "lora", "lora-scale", "checkpoint"].forEach((id) => {
    $(id).addEventListener("input", markCustom);
    $(id).addEventListener("change", markCustom);
  });
  $("tier").addEventListener("change", () => { syncModelUI(); markCustom(); });

  // Image editing: reference upload, brush mask and the two strength sliders.
  $("reference-file").addEventListener("change", (event) => loadReference(event.target.files?.[0]));
  $("mask-clear").addEventListener("click", clearMask);
  $("mask-fill").addEventListener("click", fillMask);
  $("reference-remove").addEventListener("click", removeReference);

  // Identity references: 1..10 PNG data URLs, weight and encode resolution.
  $("identity-file").addEventListener("change", (event) => loadIdentityRefs(event.target.files));
  $("identity-thumbs").addEventListener("click", (event) => {
    const button = event.target.closest("[data-identity-remove]");
    if (!button) return;
    state.identityRefs.splice(Number(button.dataset.identityRemove), 1);
    renderIdentityRefs();
  });
  ["identity-weight", "identity-encode-side"].forEach((id) => {
    $(id).addEventListener("input", renderIdentityRefs);
  });
  const maskCanvas = $("mask-canvas");
  maskCanvas.addEventListener("pointerdown", beginStroke);
  maskCanvas.addEventListener("pointermove", moveStroke);
  maskCanvas.addEventListener("pointerup", endStroke);
  maskCanvas.addEventListener("pointercancel", endStroke);
  maskCanvas.addEventListener("lostpointercapture", endStroke);
  ["strength", "masking-strength", "brush-size"].forEach((id) => {
    $(id).addEventListener("input", syncMaskControls);
  });
  ["margin-top", "margin-bottom", "margin-left", "margin-right",
   "model-mode", "rgba"].forEach((id) => {
    $(id).addEventListener("input", markCustom);
    $(id).addEventListener("change", markCustom);
  });

  // Z-Image ControlNet Union: upload, guide preprocessing, removal and scale.
  $("control-file").addEventListener("change", (event) => loadControlImage(event.target.files?.[0]));
  $("control-remove").addEventListener("click", removeControlImage);
  $("control-reprocess").addEventListener("click", runPreprocess);
  $("control-preprocess").addEventListener("change", () => {
    state.preprocessTouched = true;
    if (state.controlSourcePng) runPreprocess();
  });
  $("control-preprocess-side").addEventListener("input", syncPreprocessSideHint);
  $("control-preprocess-side").addEventListener("change", () => {
    syncPreprocessSideHint();
    if (state.controlSourcePng) runPreprocess();
  });
  $("control-scale").addEventListener("input", syncControlScaleHint);
  $("seed-dice").addEventListener("click", () => {
    const words = crypto.getRandomValues(new Uint32Array(2));
    // 53-bit safe JS integer (keeps full precision in JSON while avoiding 32-bit cap).
    const seed = (words[0] & 0x1FFFFF) * 0x100000000 + words[1];
    $("seed").value = String(seed);
  });
  $("generate").addEventListener("click", submit);
  $("jobs-refresh").addEventListener("click", refreshJobs);
  $("job-rows").addEventListener("click", jobAction);
  $("gallery-refresh").addEventListener("click", refreshOutputs);
  $("gallery").addEventListener("click", onGalleryClick);
  $("select-all").addEventListener("click", () => {
    state.outputs.forEach((o) => state.selection.add(o.name));
    renderGallery();
  });
  $("clear-selection").addEventListener("click", () => { state.selection.clear(); renderGallery(); });
  $("delete-selected").addEventListener("click", deleteOutputs);
  $("restore-selected").addEventListener("click", restoreOutputs);
  $("unload-btn").addEventListener("click", unloadEngine);
  $("memory-profile").addEventListener("change", changeMemoryProfile);
  $("lightbox-close").addEventListener("click", closeLightbox);
  $("lightbox-download").addEventListener("click", () => {
    if (state.lightboxUrl) window.open(state.lightboxUrl, "_blank", "noopener");
  });
  $("lightbox").addEventListener("click", (event) => {
    if (event.target.id === "lightbox") closeLightbox();
  });
  $("toast-close").addEventListener("click", hideToast);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeLightbox();
  });

  // Model weights: downloads, resumable transfer controls, manual addresses
  // and the config-file merge. Every action goes through a snake_case API
  // that only accepts file ids / variant ids / control verbs.
  $("models-refresh").addEventListener("click", () => refreshModels());
  $("models-download-required").addEventListener("click", () =>
    postModelsDownload(downloadPayload({ files: [] })));
  $("models-download-all").addEventListener("click", () =>
    postModelsDownload(downloadPayload({ all: true })));
  $("models-pause").addEventListener("click", () => postModelsControl({ action: "pause" }));
  $("models-resume").addEventListener("click", () => postModelsControl({ action: "resume" }));
  $("models-reset-all").addEventListener("click", () => {
    if (!confirm("Discard all .qzi-part / .qzi-etag temporary files? Completed weights are untouched.")) return;
    postModelsControl({ action: "reset-all" });
  });
  $("models-variant-select").addEventListener("change", (event) => {
    state.globalVariant = event.target.value;
    state.modelVariants = {};
    renderModels();
  });
  $("models-groups").addEventListener("click", (event) => {
    const summary = event.target.closest("summary[data-group]");
    if (summary) {
      const groupId = summary.dataset.group;
      // The browser toggles <details> after this event, so read it next tick.
      setTimeout(() => {
        const details = [...$("models-groups").querySelectorAll("details.model-group")]
          .find((d) => d.dataset.group === groupId);
        if (details) state.modelGroupsOpen[groupId] = details.open;
      }, 0);
    }
    onModelsAction(event);
  });
  $("models-groups").addEventListener("change", onModelsVariantChange);
  $("manual-load").addEventListener("click", loadManualGuide);
  $("manual-download").addEventListener("click", downloadManualGuide);
  $("manual-copy").addEventListener("click", () => copyText(state.manualGuide, "manual guide"));
  $("config-preview").addEventListener("click", previewConfig);
  $("config-copy").addEventListener("click", () =>
    copyText(state.configPreview?.merged_json, "merged config JSON"));
  $("config-apply").addEventListener("click", applyConfig);
}

async function boot() {
  wire();
  syncModelUI();
  renderIdentityRefs();
  await Promise.all([refreshHealth(), refreshPresets(), refreshJobs(),
                     refreshOutputs(), refreshModels(false)]);
  connectEvents();
  modelsPollLoop();
  // Safety net for browsers/proxies that buffer SSE: reflect job state anyway.
  setInterval(() => {
    const busy = [...state.jobs.values()].some((j) => j.state === "queued" || j.state === "running");
    if (busy) refreshJobs();
  }, 3000);
  setInterval(refreshHealth, 30000);
}

boot();
