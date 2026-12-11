# C reset nonfinite — independent source/raw investigation

**Причина пока не доказана. Самая полезная следующая проверка — отделить repeated physical rebind от первоначального VMM allocation, одновременно зафиксировав state непосредственно до и после retirement последнего PP240.** Current C остаётся FAIL; шесть успешных diagnostic requests не отменяют исходный clean mismatch и новый DONE nonfinite.

## Что raw действительно показывает

В `01-N1/00-T1/engine.log` строки1099–1115: cold reset input241, resume0, PP240/p0=0, все4owners отображают по8MiB, затем все4retire; первый native window p240/T1 заканчивается `nonfinite`, output0. Перед этим идут четыре phases с rows15636/mapped20MiB: cap512/1/2/3. Warm-C04 ранее выполнял те же PP240 и8MiB и был exact.

**`(#879)` — номер исторического guard/issue, не количество плохих logits.** `src/program/generate.cpp:11335–11343` печатает буквальную строку `(#879)` и только позицию/row; счетчик там отсутствует. Поэтому исходное root-analysis поле `nonfinite_logits:879` не подтверждено. Сам реальный nonfinite failure подтверждён.

Raw env показывает KNOWN0, MTP_STAGE0 обе0, KV_PREFETCH отсутствует, KV_HOST_DMA отсутствует, P2P helper отсутствует. All6completed request outputs и end-of-request committed/raw state равны OFF. Это не сравнение state на L240 перед неудачным первым decode: такого boundary witness текущий packet не содержит.

## Проверенные ownership и bounds

Все ссылки на четыре новых stage pointers в candidate `src/prefill/prefill.cpp`:

-1769–1773: назначение только `m.stage.{k_q,v_q,k_scale,v_scale}`.
-3156 и3684: prefix staging; actual KV_PREFETCH OFF, а failed PP имеет p0=0, поэтому `kv_stage_from_host` получает0blocks и сразу возвращается (`src/kernels/cuda/kv_stream.cu:254–261`).
-3724–3726: `kv_append` на owner `m.cs`, stage descriptor передаётся kernel by value (`src/prefill/kernels.cu:2317–2325`). Kernel2048–2098 пишет identity row `((pos/4)*2+head)*4+pos%4`.
-3870–3897: QSA читает те же stage pools на `m.cs`; gfx906 tensor path сразу declines (`qsa_prompt_attn.cu:2262–2263`), fallback запускает kernels непосредственно, без capture stage pointer в graph (`qsa_decode_attn.cu:1197–1233`).

Failed PP240 использует122,880B каждого codes range и3,840B каждого scales range; каждый фактически mapped на2,097,152B.240кратноpage4. Arithmetic mismatch row_bytes/page rounding здесь не найден; простое увеличение+256guard не обосновано этим failure.

Session reset отдельно очищает native state и resident KV и синхронизирует owner streams (`generate.cpp:14935–14943`, `session.cpp:169–192`, `layer.cpp:982–1016`). Authoritative host KV за новой длиной сохраняется по исходному контракту; valid prefix до этой точки был exact. MTP получает `R_rows`, не stage pointers (`generate.cpp:11548–11578`); default `sync=true` (`mtp.hpp:95–96`), actual HIP per-group path синхронизирует свой stream (`mtp.cpp:1665–1681`).

Active HC drain действительно join-ит всю цепочку и проверяет cs/copy/kv_copy каждого owner (`candidate prefill.cpp:5590–5617`). Повторное ignored bool в5698 — отдельная local error-handling слабость, но подтверждения outstanding stage work при успешном active path не найдено. Не объявляю её причиной NaN.

## Одна приоритетная гипотеза и минимальный discriminator

**Гипотеза: повторный destroy/recreate physical backing на стабильных VA является необходимым trigger — через mapping/coherence/lifetime либо collateral effect на сохраняемые buffers.** Точная изменённая операция: `t1_pp_stage_backing.hpp:57–76,117–128` каждый раз делает Unmap→Release→Create→Map→SetAccess→memset/sync и затем Unmap→Release. Previous pooled-storage proof проверял прежде всего grow/replay; он не доказывает эту многократную rebind последовательность внутри four-owner model. Это гипотеза об операции, а не установленный ROCm bug.

Сделать один временный host-only diagnostic mode поверх C: сохранить первоначальное full backing404MiB/owner до destroy, не выполнять begin/end unmap/release; на begin оставить прежние fixed VA, прежнюю арифметику и zeroing используемой области. Startup admission и placement остаются исходными. Это контроль C allocation без повторной смены physical backing; экономия памяти в нём намеренно не заявляется.

В обеих ветках оставить исходную последовательность7requests, caps и PW2, без сокращения ранее успешных caps. Нужен прежний state/output oracle. Не считать один PASS доказательством устранения nondeterminism.

**Минимальный boundary witness в том же diagnostic binary**, только для p0=0,n=240: после имеющегося successful root drain (`prefill.cpp:5733`) и перед physical retirement записать full owner GDN/PLE/valid-KV hashes и finite count последнего residual row; повторить hashes после retirement до возврата в native decode. Если PP state уже отличается/неfinite до retirement, ошибка возникла в PP и unmap-at-end исключается как начало poison. Если до retirement state exact, а после меняется — получен прямой collateral lifetime witness. Если обе границы exact, искать первый native graph/read; current end-of-request hashes этого не разделяют.

Если этот hook локализует poison внутри PP, следующий узкий шаг — finite counters до/после QSA и MoE на первом отличившемся owner/layer, с чтением после уже существующего drain. Не нужны новые scheduling policies или массовый kernel retuning.

`STRATA_DBG_NAN` содержит готовые похожие probes, но synchronizes/readbacks каждый MoE layer и общий `static reported` между owner threads. Его HC_UP_F16 gate при actual R2 не меняет arithmetic, потому что `STRATA_HIP_PROMPT_F16` отсутствует и prompt_f16()=false (`gemm.cu:542–568`); всё же это тяжёлый observer, способный скрыть timing trigger. Для первого boundary discriminator отдельный маленький hook точнее.

Никакие frozen files не менялись; GPU/build/lease/STOP не запускались. Следующий hardware packet должен отдельно привязать свежую selected recovery identity, включая R3, если rollout уже завершён.
