# بهینه‌سازی inference: دسکتاپ، مدل‌های مختلف و مسیر موبایل

تاریخ بررسی منابع و سیستم: ۲۰۲۶-۱۲-۱۲.

> این سند عددها و اندازه‌گیری‌های تاریخی همان تاریخ را نگه می‌دارد. مسیر cold start فعلی و تأییدشده در بخش «اجرا روی همین سیستم» به‌روز شده است.

## نتیجه و محدودهٔ واقعی

- سیستم فعلی: RTX 4060 با ۸ GiB VRAM، i5-12400 با ۶ هستهٔ فیزیکی، حدود ۱۶ GiB RAM.
- تنها مدل معرفی‌شده توسط Ollama: `qwen3.5:4b`، معماری `qwen35`، وزن‌های `Q4_K_M`.
- وزن متنی موجود: **۲٫۴۶۷ GiB**؛ فایل projector تصویر: **۰٫۶۲۹ GiB**.
- هیچ مدل/بستهٔ سنگینی دانلود یا نصب نشد؛ وزن‌ها بازنویسی یا دوباره کوانتایز نشدند.
- هیچ کلاک، محدودیت توان یا تنظیم سیستمی تغییر نکرد.
- پردازهٔ دیگری هم‌زمان از Ollama استفاده می‌کرد. بنا به انتخاب کاربر متوقف نشد.
  **درصد بهبود سرعت/حافظهٔ قابل‌استناد نداریم**؛ تست اولیه برای مقایسهٔ قبل/بعد معتبر نیست.
- این کار موتور تازهٔ CUDA/NPU، الگوریتم عمومیِ فشرده‌سازیِ بدون اتلاف، یا اپ موبایل ساخته‌شده نیست.
  لایهٔ runtime و برنامه‌ریزی مدل مستقل از نام مدل است؛ پشتیبانی معماری و kernel همچنان به موتور وابسته است.

## اصلاح‌های واقعی

### ۱. گزینه‌های Ollama اکنون واقعاً اعمال می‌شوند

کد نسخهٔ نصب‌شدهٔ Ollama بررسی شد: `/v1/chat/completions` فیلد `options` را به گزینه‌های runtime منتقل
نمی‌کند. ارسال `num_ctx`، `num_batch`، `num_thread` و بعضی samplingها در آن مسیر، بهینه‌سازیِ ظاهری بود.

با `ollama_native: true` درخواست به `/api/chat` می‌رود و پاسخ NDJSON به قرارداد OpenAI/SSE تبدیل می‌شود.
متن، reasoning، tool call، JSON schema، تصویر base64، usage، توقف تولید و قطع اتصال پوشش داده شده‌اند.
مسیر Agent هم از همین تبدیل استفاده می‌کند. فیلدهای ناسازگار مثل forced tool choice و چند پاسخ هم‌زمان
به‌جای نادیده‌گرفتن، خطای روشن می‌گیرند.

`truncate: false` و `shift: false` برای جلوگیری از حذف پنهانی context در نسخهٔ فعلی ارسال می‌شوند.
برای نسخه‌های قدیمی‌تر، پشتیبانی این فیلدها را در مستندات و رفتار همان نسخه بررسی کنید.

### ۲. کیفیت با دست‌کاری خروجی جایگزین نمی‌شود

- temperature ورودی دیگر به‌صورت پنهانی روی ۰٫۵ محدود نمی‌شود.
- تنظیمات یک مدل قدیمی ۳B به تمام مدل‌ها تحمیل نمی‌شود؛ تنظیمات صریح کاربر اولویت دارند.
- حذف حروف چینی/روسی از پاسخ خاموش است؛ این حروف ممکن است پاسخ درستِ ترجمه باشند.
- grammar محدودکنندهٔ زبان فقط با `language_lock: true` فعال می‌شود.
- تنظیم فعلی تاریخچه یا پیام بزرگ کاربر را خودکار قطع نمی‌کند؛ context نامعتبر باید خطا بدهد.
- مدل ضعیف‌تر به‌عنوان fallback خودکار تعریف نشده است.
- جواب ناقص یا جواب fallback در cache مدل اصلی ذخیره نمی‌شود.
- speculative decoding صرف داشتن GPU فعال نمی‌شود؛ سازگاری و سود اندازه‌گیری‌شده لازم است.

### ۳. برنامه‌ریزی مبتنی بر metadata، نه اسم مدل

`nimblelm/inference.py` مدل‌های نصب‌شده یا فایل محلی GGUF v2/v3 را بررسی می‌کند. آرایه‌های tokenizer و
وزن‌های tensor در RAM بارگذاری نمی‌شوند. برای GGUF چندتکه وجود همهٔ shardها لازم است.

برآورد شامل وزن واقعی، K/V، تعداد slot، state مدل recurrent، ذخیرهٔ checkpoint، سقف cache پرامپت،
و حاشیهٔ runtime/activation است. Qwen3.5 فقط ۸ لایهٔ attention کامل از ۳۲ لایه دارد؛ ۲۴ لایهٔ دیگر
state recurrent دارند. فرض transformer معمولی برای همهٔ مدل‌ها درست نیست.

`estimated_fit` فقط **برآورد ظرفیت** است، نه تضمین اجرا یا بنچمارک. معماری ناشناخته با
`needs_measurement`، و بودجهٔ ناکافی با `blocked` گزارش می‌شود. بودجهٔ موبایل باید صریحاً بودجهٔ
قابل‌استفادهٔ اپ باشد، نه مجموع RAM تبلیغ‌شدهٔ گوشی.

## اجرا روی همین سیستم

مسیر cold start تأییدشده (۲۰۲۶-۱۲-۱۸، ویندوز): مدل‌های نصب‌شدهٔ `qwen2.5:3b` و
`qwen2.5:1.5b-instruct` در `configs/gateway-local.yaml` استفاده می‌شوند. عددهای
`qwen3.5:4b` در بخش‌های تاریخی همین سند مربوط به اندازه‌گیری‌های ۲۰۲۶-۱۲-۱۲ هستند و
مدل این مسیر نیستند.

۱) Ollama (ترمینال اول):

```powershell
ollama serve
# تا آماده شدن: curl http://127.0.0.1:11434/api/tags
```

۲) llama-server (PowerShell، از ریشهٔ پروژه؛ اول Ollama باید بالا باشد چون وزن‌ها از
`/api/show` خوانده می‌شوند و دانلودی انجام نمی‌شود):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/serve-inference.ps1 -Model qwen2.5:3b -Port 8091
# تا 200 شدن: curl http://127.0.0.1:8091/health
```

۳) gateway (Git Bash روی ویندوز):

```bash
B="$(pwd -W)"
PYTHONPATH="$B/services/gateway/src;$B/packages/llm-bench/src;$B/packages/llm-agent/src" \
  python -m llm_gateway -c configs/gateway-local.yaml --port 8000 --ui-dir ui/dist
# تا 200 شدن: curl http://127.0.0.1:8000/healthz
# warmup مدل ۱٫۵B را با keep_alive 24h گرم می‌کند: curl http://127.0.0.1:11434/api/ps
```

`configs/gateway-local.yaml` فقط مدل‌های نصب‌شده را دارد؛ `warmup: true` برای `fast` با
`keep_alive: 24h` و `local` با `keep_alive: 5m` تنظیم شده است. اگر gateway را پیش از آماده‌شدن
Ollama یا llama-server اجرا کردید، آن را دوباره اجرا کنید تا warmup انجام شود.

```powershell
python -m nimblelm.cli models local
python -m nimblelm.cli plan --model qwen2.5:3b --memory-gib 6 --context 8192
```

### مسیر مستقیم llama.cpp

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/serve-inference.ps1 `
  -Model qwen2.5:3b -Port 8091
```

- به‌طور پیش‌فرض **متنی** است؛ فایل projector برای درخواست متنی بارگذاری نمی‌شود. حذف آن افت کیفیت
  متن محسوب نمی‌شود، ولی قابلیت تصویر هم در این backend وجود ندارد؛ تصویر را به `local` بفرستید.
- برای تصویر: `-Vision` با projector همان مدل. فایل متفاوت جایگزین نمی‌شود.
- از template داخل GGUF استفاده می‌شود، نه ChatML مخصوص یک مدل قدیمی.
- پیش‌فرض sampling در موتور مستقیم ممکن است با Modelfile در Ollama فرق کند؛ برای مقایسه، sampling و
  حالت thinking را در هر دو درخواست صریحاً یکسان بگذارید. launcher آن‌ها را تحمیل نمی‌کند.
- `ContextPerSlot` واقعاً برای هر slot است؛ context کل = context هر slot × تعداد slotها.
- `f16` K/V پایه است؛ `-CacheType q8_0` گزینهٔ **اتلافی و نیازمند ارزیابی** است، نه بدون افت تضمینی.
- polling صفر، اولویت معمولی، cache پرامپت محدود و چهار checkpoint استفاده می‌شود؛ نه busy polling دائمی.
- سرور به loopback محدود است. پورت اشغال‌شده باعث خطا می‌شود؛ پردازهٔ موجود کشته نمی‌شود.
- این مسیر در این جلسه تا مرحلهٔ load بررسی شد، ولی بنچمارک ایزولهٔ عملکرد/کیفیت نداشت؛ بنابراین
  گزینه‌هایش **نقطهٔ شروع محافظه‌کارانه‌اند، نه تنظیمات برندهٔ اثبات‌شده**.
- Ollama و llama.cpp مستقیم را با یک کپی از مدل هم‌زمان در VRAM نگه ندارید، مگر ظرفیت کافی داشته باشید.

## گوشی: چه چیزی عملی است؟

```powershell
python -m nimblelm.cli plan --model qwen3.5:4b --target android --memory-gib 4 --context 2048
python -m nimblelm.cli plan --gguf "model.gguf" --target ios --memory-gib 4 --context 4096
```

برای مدل فعلی، حالت فقط‌متنی با یک slot و context=2048، حدود **۳٫۵۲۵ GiB** برآورد می‌شود؛
این عدد شامل حاشیه‌هاست و **روی گوشی اندازه‌گیری نشده**. افت ناشی از کوتاه‌کردن context را نمی‌توان
برای کارهای بلند نادیده گرفت؛ انتخاب ۲۰۴۸ در این مثال صریح است، نه تغییر خودکارِ حالت دسکتاپ ۸۱۹۲.

مسیرهای قابل‌استفاده:

1. **Android / llama.cpp**: یک build سازگار با CPU/SoC و معماری مدل، از Android binding رسمی یا Termux.
   GGUF موجود را به storage خصوصی اپ منتقل کنید؛ ابتدا یک slot و batch کوچک را آزمایش کنید.
2. **Android/iOS / MLC LLM**: مدل باید در فهرست پشتیبانی compiler باشد و به فرمت MLC تبدیل و برای دستگاه
   compile شود. یک فایل GGUF به‌تنهایی مدل قابل‌بارگذاری MLC نیست. نمونهٔ تنظیمات context و prefill chunk
   در منابع رسمی آمده است؛ نام template یا پشتیبانی Qwen3.5 را حدس نزنید.
3. **NPU**: صرف وجود NPU کافی نیست؛ operatorها، quantization و SDK سازگار و ارزیابی روی دستگاه واقعی لازم‌اند.

### چرا مدل ۷۰B را نمی‌توان با یک گزینه به مدل گوشی تبدیل کرد؟

کران نظری فقط وزن، بدون scale و KV و runtime:

| تعداد پارامتر | ۴ بیت خام | ۲ بیت خام |
|---|---:|---:|
| ۸B | ۳٫۷۳ GiB | ۱٫۸۶ GiB |
| ۷۰B | ۳۲٫۶۰ GiB | ۱۶٫۳۰ GiB |

فایل واقعی معمولاً بزرگ‌تر است. دقت ۲بیت هم حفظ کیفیت را تضمین نمی‌کند. در MoE، تعداد پارامتر فعال
با تعداد پارامتر ذخیره‌شده یکی نیست؛ «47B با 4B فعال» لزوماً چهار میلیارد وزن در storage ندارد.

- **Quantization** مثل AWQ/GGUF imatrix می‌تواند نسبت به FP16 صرفه‌جویی زیادی بدهد، اما اتلافی است.
  مدل فعلی از قبل Q4 است؛ دوباره‌کوانتایز Q4→Q3/Q2 بدون وزن اصلی باکیفیت، مسیر پیش‌فرض نیست.
- **Offload/mmap** ظرفیت RAM/VRAM لازم را جابه‌جا می‌کند، نه اطلاعات مدل را حذف؛ storage I/O می‌تواند سرعت را شدیداً کم کند.
- **Pruning/distillation/sparsification** مدل را تغییر می‌دهند، داده و آموزش/بازیابی کیفیت می‌خواهند؛ plug-in عمومی بدون هزینه نیستند.
- **PowerInfer-2** نتیجهٔ ۴۷B روی گوشی را گزارش می‌کند، اما با TurboSparse-Mixtral، گوشی‌های مشخص
  با ۱۶/۲۴GB RAM و runtime مخصوص. این نتیجه به هر dense model یا گوشی قابل تعمیم نیست.

## اندازه‌گیری و شرط پذیرش

فقط در زمان آزادبودن موتور و GPU، و با وزن/template/sampling/thinking/context یکسان:

```powershell
python scripts/bench_inference.py --protocol ollama --base-url http://127.0.0.1:11434 `
  --model qwen3.5:4b --label reference --ctx 8192 --batch 512 --threads 6 `
  --thinking on --tasks all --rounds 3 --max-tokens 4096 --gpu --isolated --output benchmarks/results/reference.json

# پس از آزادکردن مدل قبلی، سرور مستقیم را با همان context اجرا کنید.
python scripts/bench_inference.py --protocol openai --base-url http://127.0.0.1:8091/v1 `
  --model qwen3.5:4b --label candidate --ctx 8192 --thinking on --tasks all --rounds 3 `
  --max-tokens 4096 --gpu --isolated --output benchmarks/results/candidate.json

python -m nimblelm.cli verify-inference benchmarks/results/reference.json benchmarks/results/candidate.json
```

`--isolated` گواهی دستیِ اپراتور است، نه کشف خودکارِ همهٔ پردازه‌های مزاحم. آن را زیر بار هم‌زمان نگذارید.
در مسیر OpenAI تنظیم `--ctx` برای تطبیق گزارش ثبت می‌شود؛ **خود سرور باید با همان context اجرا شده باشد**.
`options` در یک سرور OpenAI تضمین نمی‌کند context عوض شده باشد؛ تنظیم واقعی سرور را بررسی کنید.

گزارش TTFT اولین توکن، زمان اولین متن نهایی، کل زمان، شمار توکن و زمان داخلی decode را جدا می‌کند.
reasoning ممکن است صدها توکن قبل از جواب نهایی مصرف کند؛ خاموش‌کردن آن «بهینه‌سازی بدون تغییر کیفیت» نیست.
روی این درایور NVIDIA مقدار power در `nvidia-smi` برابر N/A بود؛ بنابراین هزینهٔ برق/ژول گزارش نمی‌شود.
GPU memory نیز مصرف **کل دستگاه** است، نه فقط یک پردازه.

بررسی خودکار، تغییر حالت thinking/context/sampling، تفاوت suite، پوشش ناقص، پاسخ ناقص، دادهٔ آلوده
و افت تست‌های قبلاً پاس‌شده را رد می‌کند. این مجموعه فقط ۱۲ smoke test فارسی/انگلیسی/کد/JSON/حافظه دارد؛
پاس‌شدن آن اثبات کیفیت عمومی نیست. برای quantization باید ارزیابی held-out، PPL/KL و تست‌های واقعی
کاربر، به‌ویژه reasoning، context بلند، ابزار و تصویر انجام شود.

گزارش اولیهٔ این جلسه به‌صورت محلی در
`benchmarks/results/inference-20261212-ollama-reference.json` ساخته شد (این فایل در git نیست).
این گزارش **تحت تداخل و نامعتبر برای مقایسه** است؛ ۱۰/۱۲ تست ساده پاس شد و دو مورد به سقف ۱۵۳۶ توکن
خوردند. هیچ نتیجهٔ بهبود یا هم‌ارزی کیفیت از آن استخراج نشده است.

اعتبارسنجی نهایی: **۱۲۰ تست** gateway، planner، quality gate، benchmark و CLI پاس شد؛ lint فایل‌های
تغییریافته و بررسی syntax پاورشل هم پاس شدند. اجرای کل workspace
موانع قدیمیِ نامرتبط دارد: import ناموجود `Backend` در `packages/evals/tests/conftest.py` و assertion
لوگوی UI در `tests/test_brand_logo.py`. این قسمت‌ها برای این تغییر inference بازنویسی نشده‌اند.

## منابع اصلی بررسی‌شده

| منبع | نکتهٔ قابل‌استفاده و محدودیت |
|---|---|
| [Ollama v0.40.3 OpenAI adapter](https://github.com/ollama/ollama/blob/v0.40.3/openai/openai.go) و [API types](https://github.com/ollama/ollama/blob/v0.40.3/api/types.go) | تفاوت واقعی `/v1` و `/api/chat`، گزینه‌های runtime و truncation؛ نسخهٔ نصب‌شده بررسی شد. |
| [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | اندازهٔ context/slot، batching، cache، sampling و projector؛ پرچم‌ها با build محلی تطبیق داده شوند. |
| [llama.cpp Android](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md) | binding رسمی، Termux و NDK؛ هشدار مصرف context و سازگاری CPU. |
| [llama.cpp quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) | quantization از وزن اصلی، imatrix و هشدار افت شدیدِ requantization. |
| [FlashAttention، 2205.14135](https://arxiv.org/abs/2205.14135) | attention دقیق با IO کمتر؛ کاهش حافظهٔ کار، نه کاهش حجم وزن. |
| [PagedAttention، 2309.06180](https://arxiv.org/abs/2309.06180) | کاهش اتلاف حافظهٔ KV در serving؛ unified KV در llama.cpp همان اجرای vLLM نیست. |
| [Speculative decoding، 2211.17192](https://arxiv.org/abs/2211.17192) و [llama.cpp implementations](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) | نمونه‌گیری با توزیع هدف فقط با verification درست حفظ می‌شود؛ حافظه/پذیرش/هزینهٔ draft باید سنجیده شود. |
| [AWQ، 2306.00978](https://arxiv.org/abs/2306.00978) و [کد رسمی](https://github.com/mit-han-lab/llm-awq) | کوانتایز وزن با calibration؛ افت کم در ارزیابی‌های مشخص، نه تضمین بدون افت برای همهٔ مدل‌ها. |
| [LLM in a flash، 2312.11514](https://arxiv.org/abs/2312.11514) | بارگذاری انتخابی از flash؛ ظرفیت بیشتر در برابر پیچیدگی/I/O و فرض‌های sparsity. |
| [PowerInfer-2، 2406.06282](https://arxiv.org/abs/2406.06282) و [PowerInfer repository](https://github.com/Tiiny-AI/PowerInfer) | اجرای مدل‌های خاص sparse روی سخت‌افزار مشخص؛ README نیز دربارهٔ محدودیت معماری توضیح می‌دهد. |
| [MLC LLM](https://github.com/mlc-ai/mlc-llm)، [Android](https://github.com/mlc-ai/mlc-llm/blob/main/docs/deploy/android.rst)، [iOS](https://github.com/mlc-ai/mlc-llm/blob/main/docs/deploy/ios.rst) | مسیر compiler و runtime موبایل؛ به فرمت تبدیل‌شده و پشتیبانی معماری نیاز دارد. |

اعداد مقاله‌ها نتیجهٔ همان مقاله‌اند؛ به‌عنوان نتیجهٔ این سیستم یا پیاده‌سازی این پروژه معرفی نمی‌شوند.
