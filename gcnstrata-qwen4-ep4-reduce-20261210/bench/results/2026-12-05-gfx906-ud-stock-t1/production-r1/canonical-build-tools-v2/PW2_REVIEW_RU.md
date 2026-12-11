# Stock T1 PW2 / spec6: независимый source review

Статус: source review, без GPU/MI50 запуска и без изменения runtime.
Проверен v3 generate.cpp SHA256 abf5cd33484e33ab962de67eba1e85bcde7aafada7adf2fa28d98c64befdd2f8.
Корень исходников: /home/opencode/ai/GCNStrata-ud-loopfast-20261204.

## Вывод и минимальная правка

Существующий shared Drive совместим с role views в обычном PW2: CPU callbacks
обслуживаются host последовательно, native CPU pool заканчивает обе phases
до возвращения, GGUF role pointers immutable. Новых kernels или расширения
max_view_rows=4 не требуется.

В admission generate.cpp:9857 разрешить прежний pw0/spec2 либо новую ограниченную
форму pw2/spec6, сохранив общий mtp_max_t=2 и все прочие source, topology, static
placement, PCIe, FS, geometry, tail0 и suffix0 guards. Для новой формы закрепить
last-owner MTP, no spec split, capture enabled, no prefill head alias.
Прежний pw0 admission не сужать. PENALTY_PW2/KNOWN_PP4 оставить независимыми
dispatch opt-ins, не обязательной частью role-view admission.

## Source references

- generate.cpp:1401: SplitDrive; :1411: owner routing callback.
- generate.cpp:10705: parity-specific plan sinks в split_drive_b.
- src/core/verify.cpp:4685: Verifier::service, synchronous pool callback.
- src/core/expert_source.cpp:4021: role-view bound n_tok <= 4, immutable role ranges.
- src/kernels/cpu/pool.cpp:845: run_split_multi_native, завершённые CPU phases.
- generate.cpp:858 и include/strata/core/verify.hpp:668: spec_split default false.
- src/core/verify.cpp:1102: split groups; :4724: callback row count.
- generate.cpp:13106: S=spec и S_mtp=min(mtp_max_t,S).
- generate.cpp:4411: pipeline auto; gfx906 compat build требует явного pw2.
- generate.cpp:4565: MTP stage0 selection, default last owner.
- generate.cpp:16551: pl_want/pl_penalty_ok/penalty_shape/fallback.
- generate.cpp:15264: KNOWN_PP4 admission.
- generate.cpp:15072: read_credit4 handoffs, commit/drain ordering.
- generate.cpp:15150 и :17214: actual known-PP4/pipeline diagnostic counters.
- generate.cpp:4681, :6145, :6281, :10740: pipeline memory reservations/snapshots.
- generate.cpp:15032: same-allocation per-request pipeline switch.
- src/kernels/cpu/native_expert.cpp:133 и :274: IQ single/grouped arithmetic.
- generate.cpp:17389: first-logits dump расположен только в serial decode.
- generate.cpp:17664: all-owner state hash scope.

## Фактические dispatch условия

spec6/max-t2 сохраняет W1/W2 target decode и один MTP draft. Width6 используется
для known prompt rows и capacity, не означает шесть drafts. При default
spec_split=false CPU callback width6 корректно переходит на assembled blobs;
role views продолжают работать для decode W1/W2 и ragged windows до четырёх rows.
Явный spec split дал бы 3+3, но это отдельная неизмеренная форма, не рекомендация.

PW2 может остаться serial при неудаче snapshot allocation либо per-request
penalty guards. Repeat penalty требует STRATA_PENALTY_PW2=1. Разрешённый penalty
path: четыре owners, MTP W2, обычный текст, без suffix, probability acceptance
и logit bias, greedy либо coupled sampling. Coupled sampling дополнительно
требует STRATA_PIPELINE_COUPLED. Текст PP4/T2 здесь означает двухстрочное MTP,
а не LOOP T2.

KNOWN_PP4 применяется только к уже выбранному short segment длиной 7–64,
при pw2/spec6/max2, 48 слоях, четырёх owners и last-owner MTP. Guards исключают
images/batch, head alias, KV growth, helpers, FS swap, eviction/residency check,
LOGPOS и незавершённое изменение placement. Это не bulk prefill pipeline.

Actual evidence: строки strata pipeline с количеством speculative/on-path/
rollback windows, strata pipeline classes и strata known PP4 с границами
segment, width, peak, reached, stop. Startup configuration сама этого не доказывает.

## Сравнение и ограничения

PW2 дополнительно выделяет verifier/snapshot/chain memory перед sizing expert
caches; обычные CLI reserves при этом не меняются, но resident map может уменьшиться.
Диагностический A/B в одном pw2/spec6 процессе через STRATA_PIPELINE_DEBUG=1 и
STRATA_PIPELINE_SWITCH (pw=0/2) позволяет удержать одинаковый allocation/placement.
После этого нужен clean E2E без диагностического переключателя.

Default IQ_MT_MIN=2 выбирает различную single/grouped арифметику. Source обещает
bitwise serial/pipeline при IQ_MT_MIN=1, но включать этот flag молча нельзя:
он меняет arithmetic policy исходного baseline. Первое сравнение сохраняет
текущую политику; при divergence отдельно локализуется первая разница.
Role-view OFF/ON в одинаковом PW2 schedule остаётся самостоятельным exact gate.

Текущий first-logits mapper из pw0 не подходит автоматически: pipeline branch
не пишет STRATA_DUMP_FIRST_LOGITS. Raw v3 MTP hash охватывает [0,min(L,max_cells))
с потенциально inactive cells; PW2 chain пишет speculative state. ss.R hash
относится к session/prefill scratch, не verifier final_R. Scheduler comparison
должен проверять committed GDN/QSA/PLE и функциональные STOP/reset/remount/follow-up,
сохраняя raw inactive bytes для анализа.

Следующий проверяемый кандидат: narrow host admission, pw2/spec6/max2,
MTP_STAGE0=0, PENALTY_PW2=1. KNOWN_PP4 исследовать отдельно с actual coverage.
Аппаратная квалификация этого предложения в данном review не выполнялась.
