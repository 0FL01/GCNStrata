# GCNStrata — UD Dynamic 3.1 stock T1 / gfx906 (I15 donor; исторический LOOP T2 R&D)

## Живое состояние — stock T1 KNOWN R3 выбран в production; R&D продолжается

**Qualified production: stock T1 KNOWN R3 (HC R2 + bounded KNOWN_PP4), canonical runtime/source commit `d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae`, ELF `322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188`.** Published main checkpoint, full-source canonical configure/build, immutable release, idle STOP/drain cutover, HTTP smoke и независимый live readback PASS. Все9static libraries/N4/ELF byteexact R2; runtime sources не менялись. Latest selected-R3 recovery identity SHA0bfd86ae5fc8b95d2c3f23b9c22035fa75e99ec7782720416cdad25733ed43c7 after C3 job0/lease0; rollout PID2524127 and C2 PID2539964 are historical. Ordinary48layers/4owners, no LOOP adapter, nativeMTPW2, PW2/spec6, default CPU grouping, role views1, original UD3.1/HC194BF16/INT8KV resident32768, configured393216/working256K, split10/23/36, static15944slots [4271,4026,4098,3549], ownedPP4096/pipe0, reserves1600/2300. T2 PARKED.

**Выбранный release:** `/home/radneon/strata/releases/gfx906-ud31-stock-t1-known-r3-d3d6d78c-20261206`. Qualification `7224c71b0b950fd77a714e96f8270e7214db9773f2c9c636aa73121c78aa6fcf`; config `79c9bc8183af3bd6f8b53aa00500b3c313edddce5ed1188143fdf399ebf8e69d`; selected compose `ca943b8dc518912c685da50f21cab43f4631d32e0a4e7b99c376370038b593c7`; actual deployment `9009795e3803786dc381f7534e7e861135a614b07a3f06e48386827726e0b43d`. R2→R3 меняет только `STRATA_KNOWN_PP4=1`, original known rows7..64/verifierwidth6/credit4. HC short/direct/T1 ON; MTP_STAGE0=0, coupled sampled PW2 OFF, старый profile сохранён. Feature defaultsOFF; original UD/native assets inherited from immutable R2. T2 snapshots не импортированы. Clocks/voltage/system settings/budgets/reserves не менялись.

**Фактические длинные измерения (R2; matrix не перезапускался для R3):** long-context coding matrix v2 завершён: 64K PP1143.056/1143.962, TG72.155/72.537; 128K PP1200.237/1200.915, TG71.733/72.883; 256K PP1193.709/1194.268, TG57.393/63.606 (в каждой паре caps256/512). Все шесть requests действительно сгенерировали полный cap, без ignore-EOS. Root `t1-longcontext-coding-matrix-v2-root-analysis.json` SHA88c951f9c61c983a1b3480dfdceb33df66995b92570df4f613bf56f31faf3388. Начальный stock I15/serial control: PP64K1142.48/128K1201.07/256K1194.83, C04cap51237.22TG/C01cap25640.13TG; role views подняли serial до56.31/56.44TG, qualified defaultPW2 short C04cap51285.075TG. Старый R1 matrix naturalEOS69–103tokens не считать sustained256/512.

**Подтверждённый HC профит и пределы:** serial shadow1,044,096 FP32 words exact; matched default-PW2 state69requests/264owner observations, v4→v5OFF и HC OFF→ON exact. Clean ABBA shortPP C04−3.31%/C01−3.96%, без доказанного выигрыша longPP/decode; исходный strict FAIL20async cache-counter differences сохранён. Frozen HTTP HC OFF/ON имеет одинаковые10119tokens/19turns/23tools и full native IDs/MTP/prefix/PP; tests-pass264.633899→261.640317s(−1.1312%, одна пара). Те же semantic probes: logit21/29, SAVE16/16. Root proof7605748f reverified1679raw files; canonical5533source files/all9libraries/N4/actualELF byte parity. R2 включает inherited R1 state/MTP/STOP/drain/reset/remount/256K и fresh HC gates. Нет заявления об all-task correctness или превосходстве AgentOps над I15T2.

**Отклонённые и pending ветки:** новый T1 placement улучшал native TG, но SAVE достиг turn_limit12; full-suite tests-pass отсутствует. Logit28/29 probes улучшил восемь случаев и потерял один reverse-order case. Original combined HTTP job1/lease1 сохранён; budgets/goldens не менялись. KNOWN_PP4 перенесён на actual HC R2: main58/state/64K/256K PASS; отдельный partial40 дал три реальные STOP/drain/retry/remount/reset PASS. Clean36 R2 ABBA: append32 PP1511.90→1264.35ms (−16.37%), wall2441.87→2196.86ms (−10.03%), обе пары положительные, exact logical/MTP parity. Append32 естественно завершился на68tokens, это не sustained-decode claim. AgentOps v1 source-preflight FAIL сохранён; v2 PASS:42native legs/full histories/sources/usage exact,19turns23tools perarm, tests-pass264.563049→261.438545s. KNOWN0hits botharms: это nonregression, не speedup механизма. Semantic logit21/29 и SAVE16/16 exact; все8 старых ошибок сохранены. Root qualification ccd65704ef446979a86944fae728dbbb32b1a09b211eb0eba4de54b9ff3903c2 закрыта actual canonical build/release/rollout/readback; production теперь R3/KNOWN1 в исходных7..64rows. AgentOps zero-hit run остаётся nonregression, не speed claim. Original3-task routing suite2/3: runconfig достиг turn_limit12. Inherited logit-bias semantic defects сохранены.

**Профиль и следующий опыт:** P1 MTP_STAGE0 actual build + same-ELF clean ABBA завершён; candidate ELF7980e68c, 32requests, bothsame-mode full logical/output repeat PASS, R2 recovery PASS. Перенос GPU3→0 на actual15635/cap512: PP806.308→803.935, TG70.636→63.041 (−10.75%), wall+3.49%; на C04cap512 TG84.592→82.319. +377resident slots owner3 и меньше CPU misses не дали wall gain. Не продвигать: diagnostic подтвердил рост GPU reach wait, перенос peer copies и потерю overlap. QEngine-A coalescing864samples дал лишь0.8–1.7% component gain; B R32 whole-GDN проиграл61–79% при FP32exact; R8/1024 тоже exact, но whole-GDN graph+21.67% W1/+13.83% W2, tuning этой geometry family остановлен. QEngine-C actualVMM вернул404MiB/owner с теми же slots, но один из32requests нарушил exact output; FAIL сохранён, дальше fixed-prefix state discriminator. KNOWN R3 rollout и actual readback завершены. C bounded-cap diagnostic завершился NONFINITEFAIL наreset-C04 после6exactrequests; original failures сохранены. C hold-v2 actual build/ELF/object readback PASS; аппаратный held/dynamic discriminator снова дал NONFINITEFAIL: held7requests PASS, dynamic6exactrequests затем reset-C04 zerooutputs. PP240 witness показывает owner0 exact/finite, owner1 layers10:23 и downstream owners уже10240/10240nonfinite residual до текущего retirement; before/after hashes unchanged. Это локализация, не доказанный ROCm defect. R3 recovery exact/healthy PASS. C3 ordinary heap actual build + same-ELF held/phase diagnostic завершён: 28/28 full-cap requests,21cross-arm logical/committed/raw/boundary comparisons exact, обе dynamic reset finite; original VMM FAIL не отменён. hipMemGetInfo возвращает всю stage allocation, но external sysfsVRAM уN1 воспроизводимо растёт +4MiB/long repeat и +8MiB/short reset: наблюдаемая экономия400→368MiB/owner. Durable404MiB claim запрещён до plateau test. Следующий bounded C3: WITNESS0 held/phase +32cold repeats, actual physical reserve floors. Отдельный T1 memory-tail source (unusedGEMM workspace, RoPE arena omission with admission holds, foreignPLE1..3) reviewed; CPU-only build v2 и независимый actual readback PASS, hardware pending. Diagnostic observer не используется для speed claims. Target2000PP/100TG пока не достигнут. Старый actual15635 clean644.13PP/69.79TG — отдельный запуск, не заявлять gain относительно него. Старый PP trace partial (615unmatched APIs), overlapping unions не складывать.

**Recovery и rollback:** новые GPU эксперименты используют только frozen selected-R3 lease kit `t1-selected-known-lease-r3-v1`, manifest `81dc58bdb48f153f4e4666b1f965c95593866afc7d3b2a206e5d645b94e5ac67`, pins `19e0c383b0e511cf64d9b6e3e0c7eabe9374cae11416909042f060b3fadfba81`. Automatic recovery возвращает текущий R3/KNOWN1. Старые R2/R1/I15 leases для новых опытов не запускать. Immediate explicit rollback — R2 `982eaa89ca79150e99f795ac1055e745a0afe242`, same ELF322c3e3c, compose `/home/radneon/strata/compose.yaml.before-stock-t1-known-d3d6d78c-deploy-stock-t1-known-d3d6d78c-v1`, SHA`aa2f7e97e2b9b24dd4da07690b3cb696da9c3f6dd93bea164c210f13e216ae3b`. Он является explicit production rollback, не автоматическим baseline экспериментального lease. Historical R1/T2 recovery records ниже остаются только историей.

**ПРИОРИТЕТ ПОЛЬЗОВАТЕЛЯ — НОВЫЙ АКТИВНЫЙ SCOPE (2026-12-05): STOCK T1 / UD Dynamic 3.1.** Прекратить дальнейшую оптимизацию LOOP T2 и отложить T2/Slider/HyperLoop/P17 miss-only decode/старые T2-specific P16 experiments. **Взять актуальный I15 ef72eed8/de30a73d как донор оптимизаций и развивать обычный T1 inference path на нынешних original UD-Q3_K_XL Dynamic 3.1 весах.** Не откатываться на старый runtime или Q4_0 TigerGlass/B3 backbone, не подменять native UD/HC194 BF16, не менять quant/INT8 KV и резервы ради скорости. T1 = stock single pass, 48 physical/logical layers, 4 owner visits, no loop adapter/LoRA/cross-pass conditioning; native MTP сохраняется. При наличии старого lab job — завершить/остановить через штатный STOP/drain/lease restore, не начинать новые T2 gates. **Очередь: T1 baseline на I15 → восстановление и перенос V8/I1–I15 fast paths + обычного PP4/spec pipeline → новый T1 placement/memory/profile → QEngine-A prefill staging/coalescing → QEngine-B projection-conv/prefill fusion → QEngine-C dynamic VRAM aliasing → следующие сильные T1 prefill/decode гипотезы по фактическому critical path.** Сначала измерить PP/TG, не начинать с переписывания kernels. Далее автономные циклы profile→prototype→actual model→quality/E2E→qualified production; выводить квалифицированный T1 по мере готовности, не ждать окончания всего R&D. Исторический B3 V8 (2dcd45be — предок I15) уже достигал native PP1795@64K/1902@256K/1887@384K, live HTTP PP1984@125087 и TG84.1–96.1, native greedy aggregate108.67; это reference другого quant/placement, не baseline UD. Ориентир нового R&D восстановить и попытаться превзойти B3: **2000 PP t/s и 100 TG t/s**, stretch, не обязательный искусственный gate; actual T1 baseline, matched gains и AgentOps correctness решают. Полный expert residency не prerequisite и не KPI. Сохранить configured393216/working256K, текущие original UD bytes/HC194/native MTP assets, нормальные резервы и safety/rollback. Никаких GU21/IQ2/requant, KV ниже INT8/MXFP4, снижения качества или бюджетов ради tok/s. Точные действия, pinned donors и gates в новом T1 scope override ниже. Он имеет приоритет над ВСЕМИ прежними T2/QEngine/HyperLoop указаниями независимо от расположения в историческом документе.

Ниже — накопленный журнал промежуточных baselines. Их старые restore-инструкции относятся к соответствующим историческим экспериментам; для новых работ сначала сверять фактический прод и текущий заголовок.

Основной инструмент и точка входа — SSH nc-lab. На MI50 используется только указанная пользователем SSH-команда через ProxyCommand.

Новый изолированный worktree: /home/opencode/ai/strata-mi50-lain/llama-mi50-lain/.wt/ud-loopfast-20261203, ветка research/ud-loopfast-20261203, исходный commit d779cbb4bffd98635b8edce9b8d8df2ca0ad8121. В этом документе root обновляет измерения, решения, текущий production baseline и следующий эксперимент после значимых результатов.

Проверенный стартовый production: LOOP T2 d779cbb4, ELF SHA256 f6332a20843df24e05ef55de5d76fc0f73b1c57a08cb6bc58be416ad4024c0cc, loaded/healthy, in-flight/queued0; GPU labs не обнаружены. Это RECON snapshot, его нужно обновлять после каждого lease/restore и deployment.

Первичный root RECON нового UD:144 routed tensors, expert payload56,177,459,200 bytes;192 layer HC и два output HC Q8_0; head Q6_K. Значения являются фактическим tensor inventory, не доказательством полного GPU fit. В отдельном pack восстановлены все 194 оригинальных BF16 HC из pinned donor payload, без Q8→BF16 подмены.

Slider: current revision e494c4da2b1461e128e3034f1a006148dbd50d9f, raw ckpt_final.safetensors, SHA25643d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81,280,990,760 bytes. На MI50 проверены полный payload, 863 конечных F32 tensors и соответствие names/shapes/offsets d779 loader. T2, raw seven-row pass/rem conditioning, LoopCD0. Квалификация первого Stage-I checkpoint и production cutover завершены; следующие изменения проверяются относительно него. Не использовать BF16 prefolded MLX sidecar вместо raw FP32 checkpoint.

**Промежуточный production baseline I6:** main/runtime efc34d3074911d3922de409c6478380de82c43b0, treefd2c5eb6d23a4820af615270caf3d5b5a178a7b6, actual ELF37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3. Fresh canonical4973files/19.888s/ELF bit-identical; libkernels6a14 unchanged. К I5 добавлен только STRATA_LOOP_DECODE_MIXER_STACK=1, requested1,327,104B owners1/2 после admission, исходные UD experts/raw slider/HC/context/placement/reserves/MTP unchanged.

Release /home/radneon/strata/releases/gfx906-ud-loopfast-i6-efc34d30-20261203, configSHA1e7e0efada6fe6ab4dc814ef00e96d4ee809fccd0c00980ac3e86fd2d2d1b58f, ComposeSHA27c24e8d24b3a7790db225a3e18454c629a42b3dd58af50bd52648209c665cad, qualificationSHAe64e5a114d18821d9efdd8f56dec44cef3ebca9f0b4e2ae84ccb6022a45f0fbf. Deploy receipt deploy-i6-efc34d30-20261204T042053Z, production-i6-deploy-v1.exit0. Actual /proc ELF/config env/MIXER1/EQUAL1; healthy/authenticated smoke/401/oldalias19tokens; context393216/T2/4owners6visits/MTPW2/carry4/joined10; actual mixer banks580608/746496B PASS. Rollback compose.yaml.before-ud-i6-efc34d30-20261204T042053Z возвращаетI5. Production archive23590B SHA8990a4f9193d7c00ae1ef9d6a45241568ef451f51eff38105a98ec6add70494d. На этапе I6 leases восстанавливали I6. Fresh256K I6 пока не выполнялась, прежняя long qualificationI1 унаследована. Первичный launcher prepare_release имел SyntaxError до запуска release script; исправленный launcherv2exit0, production selection до cutover не менялась.

**Промежуточный production baseline I5:** main f71a4bae28cc417d83353e3600526331ae951b4c, tree84a63f119428b6a98c0a129e3434a3b1ecb04997, actual ELF2aa8fcb2fc64699f60fdd53cf62a5f58aebd1e223c73861bb4ca02e56a36e7b8. К I4 добавлен только serial LOOP full-snapshot reuse, STRATA_LOOP_EQUAL_PREFIX=1. Fresh canonical build19.4426s,4972files verified, ELF bit-identical qualified candidate; kernel6a14 неизменна. Assets, expert bytes, placement/reserves/context/MTP unchanged.

Release /home/radneon/strata/releases/gfx906-ud-loopfast-i5-f71a4bae-20261203; configSHA6f2093af0081effc4487101111f8d6d6b8d24217799c347f6230a90721b26bdc, ComposeSHA7f9a7b1e41363f1a5684ab5e43504c9d475d66ca09f25180592bf9794b96ac6b. Deploy receipt deploy-i5-f71a4bae-20261204T032326Z, production-i5-deploy-v1.exit0. Actual /proc ELF/all config env/EQUAL1, healthy/authenticated smoke/401/oldalias19tokens, context393216/T2/4owners/6visits/MTPW2/carry4/joined10 PASS. Rollback compose.yaml.before-ud-i5-f71a4bae-20261204T032326Z возвращает I4. Archive18122B SHA992039fafca8490d727ae2682dae5e99759f97c81adf24dff81f7ced76975ea6. На этапе I5 leases восстанавливали I5.

I5 qualification:52native requests в ABBA,72owner/18tail active committed-state fingerprints, STOP/reset/edited/W1/W2; два отдельно scoped inactivePLE remount различия owners1–3. Native full-repeat TTFT~1.14s→52ms, правильный16-token response wall~1.545s→0.451s. HTTP full6144 повтор без partial snapshot16.952s→54ms TTFT/17.360s→0.460s wall, actualW2verify/MTP/JSON identical. Parser-hold144.723→144.413s, identical7turns/7tools/source/tests-pass; практически без общего task speedup. ColdPP/decode/ordinaryappend не объявляются ускоренными. 256K inherited I1/I4, fresh I5 long qualification пока не выполнялась.

**Промежуточный production baseline I4:** main e822ab5abda8d5a9133c5d4515243711ce5568aa, tree12d6d44fbfa6e14742b5c8920707c68377160849, actual ELF912f0cfd0c211ceb22358656bcd3efca70280fe261a0a9fbffc5979d7658d9a5. К I3 добавлен direct resident UD MMQ (38/48 физических слоёв), runtime DIRECT1/UD1/ring-direct0. Kernel library6a14e454 неизменна. Fresh canonical build19.256s,4971 файлов source сверены. Assets, expert bytes, placement, reserves, context, LOOP/MTP не менялись.

Release /home/radneon/strata/releases/gfx906-ud-loopfast-i4-e822ab5a-20261203; configSHAde7b47499bd836e0f8b401359197ba988ccb4c37c8719d3b2483c86a8c1be975, ComposeSHA057c7a92beb48d4e9c4d558e01f9fd75b7146b0b93952fcc54a78b33cae35cc8. Deploy receipt deploy-i4-e822ab5a-20261203T230915Z, production-i4-deploy-v1.exit0. Actual /proc ELF, healthy/authenticated smoke/401/oldalias19tokens, context393216/T2/4owners/6visits/MTPW2, carry4/joined10 PASS. Rollback compose.yaml.before-ud-i4-e822ab5a-20261203T230916Z возвращает I3. На этапе I4 leases восстанавливали I4.

Квалификация I4:80 component exact/canary cases на GPU0/2;40 exact ABBA outputs/protocol/MTP;40 owner+10 tail state fingerprints; real parser-hold7turns/7tools exact trajectory/final source/tests-pass. Correct append32 native-wire TTFT1159.039→1133.324ms (−2.219%), wall1560.029→1534.827ms (−1.616%). TG fixed493 +0.165%, выигрыша decode нет. Real task143.632345→143.509574s (−0.0855%), фактически без изменения: не заявлять ускорение полной задачи. State diagnostic counter329,723,136,000B avoided gather — счётчик пропущенных копий, не измерение bandwidth. Полная 256K qualification унаследована из I1 при exact арифметике/неизменных allocations, заново после I4 не прогонялась.

**Промежуточный production baseline I3:** main3305e9e130e19eac1b7751f6501a34cd7091934f, tree98d4c33a59ec3a707bdbb91c4cdda0dfdf6251cf, actual ELF cf170ae0577f7eb22601b884ae606d1a02c83e5ac7bd9237ff59cea25846a71f. Fresh published build23.655s,4968 canonical archive files identical, kernel library6a14e454 bit-identical qualified candidate. К I2 добавлен только STRATA_GFX906_BF16_DENSE_W2=1. Assets/expert bytes/placement/reserves/контекст/MTP/LOOP неизменны.

Release /home/radneon/strata/releases/gfx906-ud-loopfast-i3-3305e9e1-20261203; configSHAfe9e928b2b585d8ad5c31b26b2b019552afbf909ae576c6b09320d4dc64544dd, ComposeSHA126113872a89375662b09a88a20ce0456000d7ce00f4cd275b88eb21c14974c1. Deploy receipt deploy-i3-3305e9e1-20261203T191046Z, exit0; actual /proc ELF + Q6/BF16flags1, healthy/authenticated smoke/401/alias19tokens/context393216/T2/owners4/visits6/MTPW2/carry4/joined10 PASS. Rollback compose.yaml.before-ud-i3-3305e9e1-20261203T191047Z возвращает I2. На этапе I3 leases восстанавливали I3. Receipt archive14091B SHAc82a234d0b4e62334885e69081221bb9fae20a571f3f7a5986d468fcb5df43ae.

**Промежуточный production baseline I2:** main commit795e0488ee28d07a617a596029ffe6f4d64c4e73, tree6bc057d2b3a7103c7d54a9cc829bfb9b6926c7aa; фактически запущенный ELFdb87a7c7d1cd2f85e65bf34b42398c361eccf64d79e1fb1fc3b3cc5890ae52ef. К I1 добавлен только STRATA_GFX906_Q6_DENSE=1. Source4963files сверены с canonical published git archive; свежий build26.06s дал bit-identical ELF и kernel library7f4913f6. Release /home/radneon/strata/releases/gfx906-ud-loopfast-i2-795e0488-20261203, config qwen38-ud-q3_k_xl-slider-v31-loop-t2-795e0488-20261203.json SHA9e4dc82c3d8c2867470107cc25f5c1f2310848c017110cd282c49ad4d9a72142; Compose SHA3cd065057851cf81cd78cca6b0f83e074dde2a866653328282bb20d281d16951. Immutable I1 model assets переиспользованы relative links; routed experts/placement/VRAM неизменны.

Deploy /home/radneon/strata-rd/ud-loopfast-20261203/deploy-i2-795e0488-20261203T182543Z, production-i2-deploy-v1.exit0. Healthy, actual /proc ELF и Q6 env1, authenticated API/401 безключа/oldalias19tokens, LOOP2/owners4/visits6/MTPW2/carry4/joined10 подтверждены. Backup compose.yaml.before-ud-i2-795e0488-20261203T182543Z возвращает I1. На этапе I2 новые GPU leases восстанавливали I2; после cutover I3 они восстанавливают I3. Receiptarchive13296B SHAbf12b3d82d982c8e4868c4fa81b73b1ec5d1cac354413cb82ba434934be7ca20.

**Промежуточный production baseline I1:** commit1114d87bf504bc55c4707f2e6aff16185c2132bd в main; ELF4b6f791d7945464d06105a3b881e279370303de21a6be79efd3f39cfabd6436f. Fresh build опубликованного source tree896915c839c6bd8fc9c85b8a6e1757aa77504fe8 bit-identical квалифицированному ELF. Release: /home/radneon/strata/releases/gfx906-ud-loopfast-i1-1114d87b-20261203. Config: qwen38-ud-q3_k_xl-slider-v31-loop-t2-1114d87b-20261203.json SHA9ce7b7714bb5521780917cad057c80e40ebac0c78b79569ff18fec508bbdce85; выбранный Compose SHA87be508a9bac977ef23934de5b1c5d8eee00ea3e2a73cc22562e44d80d0b7d3b.

UD original-HC194 + raw FP32 slider v3.1 T2, LoopCD0, CPU_IQ1/Q5_MMQ1/DEQUANT_WIDE1, исходный expert payload byte-for-byte, прежние split10,23,36/reserves1600,2300/MTPW2/working256K/configured393216. Каноническое имя Qwen3.8-Flash-Next-UD-Q3_K_XL-LoopT2-slider-v3.1; старое B3 имя оставлено API alias. Cutover receipt: /home/radneon/strata-rd/ud-loopfast-20261203/deploy-i1-1114d87b-20261203T165710Z; production-i1-deploy-v3.exit0. Фактически прочитанный /proc GPU-process ELF совпал; healthy/authenticated smoke/401 без ключа/alias completion/LOOP2/owners4/visits6/MTP2/carry+joined прошли. Это исторический переход B3→I1; для новых leases действует текущий baseline I4 выше.

Квалификация I1: CPU exact ABBA; Q5 numerical ABBA; wide360bitcases + exact modelABBA;3 repository AgentOps tasks; отдельный frozen C04 iterative43/43; long-context10/10 до256K. На трёх repository tasks UD_SL (wideoff)484.874437s против same-engine B3_AL652.249273s, оба3/3; это −25.66%, один запуск/task. C04 iterative (wideon)147.576515s против159.115237s, оба43/43. One-shot C04 у UD остаётся41/43; не скрывать. Alesha контроль на3tasks471.626137s, быстрее slider на этой малой выборке; преимущества slider по качеству не доказаны.

Квалификация I3: narrow BF16 router/indexer W2, defaultOFF STRATA_GFX906_BF16_DENSE_W2; perf ELF cf170ae0577f7eb22601b884ae606d1a02c83e5ac7bd9237ff59cea25846a71f. Component на GPU0/2, model ABBA, committed-state gate и парный real AgentOps PASS. На фиксированных493 tokens TG11361.75→10679.00ms (−6.0092%), 43.391→46.165tok/s; parser-hold148.905002276→144.129582430s до tests-pass (−3.2070%), одинаковые7turns/7tools/0errors, application trajectory и source. Это incremental exact qualification, не новая широкая quality оценка. I3 опубликован и развёрнут, фактический baseline выше. Fresh natural profile221236 разобран. PP lifetime v3 подтвердил освобождение10.482GiB, но полный retire/recreate добавляет~0.34s/turn. Secondary admission +904slots и arena +2328effective slots прошли hardware screen, но оба дали2/3 AgentOps против3/3 I3 и отклонены. Полная residency не доказана.

Операционное правило: root владеет MI50 lifecycle и единственным GPU lease. Не более одного сабагента одновременно. Успешные квалифицированные оптимизации последовательно интегрируются, коммитятся, пушатся в main и деплоятся; неуспешные не продвигаются. Прод должен восстанавливаться между циклами.

## Исторический следующий шаг на этапе I5

Production I5 main f71a4bae / ELF 2aa8fcb2… — текущий baseline. Equal-prefix state gate run033241 завершился job/lease0: H0/H1/E1, 19 requests/arm, 72 owner/18 tail hashes, STOP/reset/actual W1/W2/edited prompt/return PASS. Все active committed состояния, owner0 PLE, tail residual и draft MTP точны. Ровно шесть заранее source-proven неиспользуемых ple_prev owners1–3 различаются на двух full-remount tags; raw diffs сохранены, canonical body не менялся. Archive147643B SHA48a28a39469cfcdd8d8ba10c54e16556b9aa04eda164610ffb39ab8aa67bcbca.

Equal-prefix native performance run035234 завершён job/lease0, C0/E1/E1/C0 по13requests. Все outputs/protocol/MTP exact, у двух повторов намеренно resume6112/read32→resume6144/read0. Remount TTFT1142.764391→52.266526ms (−95.426%), wall1544.628467→451.486874ms (−70.771%). Повтор TTFT1140.919935→51.862826ms, wall1544.556546→450.481429ms. Оба порядка совпали; restore включён, HASH0. Обычный append32 и decode не объявляются ускоренными этим flag. Archive121688B SHA46cb8553395b5c3232bc3cf13203f1fa0c741037e7bfa5dd65fc3b2c46531191. Public analyze_equal_prefix.py проверен независимо general, замороженные input/I4 reference pins и реальные diagnostic markers исправлены до публикации.

HTTP + real AgentOps run040209 завершён job/lease0; I4 восстановлен actual912f/healthy/authenticated. На свежем server ровно6144-token full snapshot, без partial6112: C0 re-read6144, E1 restore6144/read0. HTTP first-content TTFT remount16.952479→0.054354s, fullwall17.359571→0.459895s; repeat16.951979→0.054093s, fullwall17.359238→0.460806s. Cold first unchanged19.304→19.301s; это не cold-PP speedup. Correct JSON/finish/MTP совпали; rawSSE, metrics +1request, actualW2verify и дваequalmarkers доказывают native generation, не responsecache.

Реальный parser-hold C0/E1 оба tests-pass:144.722773→144.413014s (−0.214%, практически без изменения), одинаковые7turns/7tools/0argerrors, trajectoryeea12f89… и finalsourceb2cceecf…. Один paired noninterference gate, не новый широкий quality benchmark. Archive1242899B SHAbec97e96f3495c4854026e2676c6ab356ad7a5db8da380f16495de8a68539f38. Новый perf ELF2aa8fcb2…, sourcegenerate4c65fe12…, patchb8b6d05f…, kernel6a14… опубликован и развёрнут как I5 (receipt выше).

Mixer-stack-i4-model-v1 run034444 завершил C0 и M1, по10 exact outputs/protocol/MTP. Затем gate ошибочно потребовал hipMemGetInfo charged_delta>=requested_bytes. Фактически hipMalloc success, четыре positive native W1/W2 graph и execution есть, requested580608/746496B, оба global delta0. Возможная субаллокация не измерена; это не бесплатная память и не доказательство physical residency. I4 восстановлен, failure archive88070B SHA7b7b224110aa57e2e4734e34b7e7f804764b1c7b81aae4a3572d9db85f273a46. Неполная пара TG10750.3→10593.3ms не доказывает gain.

Mixer-stack-i4-model-v2 исправил только ошибку global free delta; source checks PASS, hardware не запускался, поскольку baseline уже I5. Root перебазировал unchanged mixer semantics поверх I5, сохранив EQUAL_PREFIX1 в обеих arms. Patchf7f86430127b5c540c443876632b352d998ad66d540af49c12bc4bb2632fe3c1, genb3489fc4…, остальные5sourcefiles byte-identical I4 mixer. Build80.9697s, ELF37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3, kernel6a14 unchanged.

Сейчас единственный GPU lease — mixer-stack-i5-model-v1 PID631503. C0/M1/M1/C0 original10requests, SAME EQUAL1, positive capture и exact outputs/MTP gates. Harness12048B SHA7bee48407f4c365a894acc835cd94bfc24568b85c5eabd542faa775a5d86e6fe; manifest7f9d3ad88c8c6dd6c928a49d8da23950929d74b8922e9d06bd31e0e70fe6111c. Новый collector_i5 проверяет restore actual2aa8. CPU builds завершены до lease. General готовит I5 strict state candidate/harness, без hardware/build до положительной ABBA; обе arms EQUAL1, fullremount6144/read0, PLE между arms сравнивается строго. I4 state source/harness подготовлены, но не запускались и не являются новым результатом.

Операционная находка: NC origin использует SSH. Для стандартного git push работает GIT_SSH_COMMAND с явным ~/.ssh/lain/IdentitiesOnly/BatchMode/ConnectTimeout8. Две попытки передать1.28MBgenerate через GitHub tool потеряли runtime, проверка expectedblob34f4…вернула404; main не менялся до обычного git commit/push. Код опубликован нормальным Git, без обхода доступа. ChatGPT local executor остаётся unavailable; SSH/MI50/repository работают. Итоговый Drive upload пока не выполнен. Ресерч и receipts сохраняются remote и наNC.

Закрытые ветки после I4: Q8 R2 component W2 −9,3%, но steady model −0,105% на уровне шума; HC rows4 down graph +53%; fixed-pass GPU0 helper mode1 C04 TG +2,277% и wall +1,463%, correct JSON tasks не ускорились. Helper меняет арифметику и MTP/trajectory, поэтому наблюдаемую разницу нельзя целиком приписать PCIe; exact shadow отдельно PASS. Эти flags в проде выключены.

При положительном equal-prefix gate нужен отдельный performance прогон без state readback; при значимом выигрыше — HTTP/API и целевые cache/retry проверки, интеграция/main/canonical build/deploy с новым receipt. Mixer дальше допускается только при воспроизводимом модельном выигрыше. Полная физическая residency UD и zero-doorbell LOOP пока не достигнуты; guard ALL_RESIDENT не обходить. Архивы предыдущих completed runs находятся в artifacts/ud-loopfast-20261203; исторические pending строки ниже не означают живые процессы.

## Журнал значимых решений

- I3 natural profile221236: before/trace/after same192tokens, MTP87/104. Natural TG mean3983.5ms; trace4542.0ms (+14.02%), wall+8.51%, поэтому trace не throughput benchmark. Clock correlation PASS, phase boundary uncertainty0.889ms. Decode observed union4542.395ms: busy4262.351, arithmetic3825.288, all-GPU idle280.043; concurrency1/2/3/4 GPU2782.351/1438.208/38.156/3.636ms. Это observed activity, не occupancy и не причинный critical-path DAG. NormalQ6 union805.324ms (old951.426), BF16 projections212.302ms (old603.465), HC755.411ms, GU613.584ms/down520.870ms, Q8dense440.425ms. PP241 now GEMM952.398ms/MMQ925.143ms/gather114.559ms; dequant19.337ms (old639.653). Не складывать перекрывающиеся family durations и не объявлять их всем устранимым wall time.
- I3 profile raw9347983B SHA3272ff342813b9b514b69811b8366d72f9029c854df5622ae064fbda3361e341; analyzer979b6ba285d8c6256b1561dc7ccd1fae457e77d096148802acb539aa88c3ab00, analysis851293B SHA148159070aff777ebcfd27fda71d50d84cff284939b3e492bfa8857cbb8bc327. Analyzer учитывает Q6KTraitsSigned и пиннит native_bf16 source. После всех запросов снова проявился уже известный profiler cleanup SIGABRT: root-owned /tmp/rocprofv3_attach_7.pkl не удаляется user1000. Job/lease1 сохранён как failure; raw trace usable diagnostic, successful stability run не заявлен. I3 restore actualcf170/healthy/authenticated smoke подтверждён. Не менять inference ради этого profiler teardown.
- PP lifetime/state combined source53260e91, build82.99s, ELF5f6f48efbc8e16638ac4d009963977a3b3b6ea3cb098aad0811c7fba4db09fbb; kernel archive6a14e454 bit-identical I3. Harness v1/run221911 остановился на контрольном H0 после12requests: новая append4096 fixture ошибочно ожидала reuse после ckpt=0. Candidate не запускался. Failure archive34633B SHA502af5b6e15e4fdc47fb7f2d8918de7f3aa3c2665784058ef963eaa8faddb12c; I3 restored. v2 fixture сохраняет live prefix (ckpt1) и использует distinct marker, чтобы older longer cache snapshot не подменял append4096 полным reuse. WireSHAf06b8c56d90a8f8f987cf10cd138e0034e78b9cd249938a6f61f428fcc1d66b7; run222334 active.
- Следующий независимый discriminator: старый memory-ledger/admission patch907d09de без смены логики перенесён на I3 source вне main. Candidate exact-secondary способен добавить slots при прежних reserves, но это numerical placement change (GPU arithmetic вместо CPU misses). Build/model ABBA ещё не запускались. GPU0 foreign-expert component отдельно готовится; serving guards/credits остаются неизменными.

- BF16 qualification завершена. Committed-state run214838: H0/H1/H2, по10requests, outputs/protocol/MTP совпали; H1/H2 canonical state identical (40owner records +10tails). Diagnostic ELF a2c03b3d и kernel library6a14e454, библиотека bit-identical perf cf170; diagnostic timings исключены. State archive78569B SHAaa6874ac98f2291639c30bca987122854b38a61a6d61630167c2e7e52077a75d. Публичный analyze_bf16_abba.py воспроизвёл exact gate против I2 и model ABBA: verify window41.6995→39.1068ms, PP gain не заявлен.
- BF16 AgentOps run215758: F0/F1 parser-hold оба tests-pass,148.905002276→144.129582430s, ratio0.9679297554. По7turns/7tools/0argumenterrors, идентичная application trajectory кроме provider IDs и finalsource. Один paired task; inherited checkpoint3tasks и256K отдельно. Archive1154736B SHAa854d47ace3fa26ab5c650be664059da8fe48a8a65a576d124877963976c3e1e. Job/lease0 и I2 actualdb87/healthy/authenticated restore подтверждены.
- Stage-II PP lifetime prototype source-only: defaultOFF STRATA_LOOP_PP_LIFETIME; owned4096/PP4/nativeT2W2/split10,23,36, fixed stager4/16/4/slab1. Retire/recreate не меняет cache, precision, reserves, credits; все переходы включены в PP/TTFT. Drain MTP+allowners, actual cudaMemGetInfo before/after, stale final_rows cleared, Session/native verifier retained. Полная cudaFree/reinit цена может отвергнуть этот путь. Patch7ce88ac5; raw19882B archiveSHAb7c3541a08f2dc80ed389cab47c082e4dbc0aabcd241495823dfe5c605e3ba9e. Hardware pending; free-space и full-fit пока не заявлены.

- BF16 component run212847, probe9bdf3b1f, devices0/2:48W2+12changedgraph+40routerchecks,61440FP32values each PASS. Rotating graph58.4535/58.4825→13.4458/13.4550us (ratio0.23003/0.23007); обе последовательностиABBA стабильны. Compiled stock/candidate VGPR16/23, staticLDS256/1024, no private/spills. Включение globalMMVF_ROWS не использовалось. Narrow modelpatch71d7f6e5cbc27007e2a052739ee9629041b2253d17e5b5a6e19836016488e467.
- BF16 model run213514 F0/F1/F1/F0:11369.2/10688.0/10670.0/11354.3ms same493TG. Все40outputs/protocol/MTP совпали и совпали с I2 reference. CPUexpert work26472/staged0, slots15887 и frozeninputs неизменны. ColdPP2936.75→2943.25ms; append32TTFT1166.680→1175.018ms, TG421.85→401.55ms: prefill speedup не заявлен. Rawarchive104114B SHA1cd280bec63bbc13d13159ee8374e40012403789983a5851bfdbe8a997a92f87. Независимый review critical runtime defects не нашёл; publicbench теперь требует ordered six-fixture list.
- Full-residency audit v2 воспроизведён root: analysisSHA35716fedd341199af2d76f7aad341c2d7b8bdf3dcbdacca195cff51c5b1d2c64. При текущем warmI1ledger full UD replacement оставляет owner0+1476MiB, owners1/2/3 deficit4094.125/3218/2768MiB. Даже optimistic fullPP+attach release даёт residual deficits828.125/592/304MiB; это расчёт, не hardware allocation. Direct layer-split change блокируют target-credit guards10/23; их не снимать. Приоритет послеI3: fresh ledger, exact admission отдельно, safe PP retire/recreate безplacement, затем GPU0 expert miss backend component. RESMP provenance371486ea подтверждает requantIQ4_XS/privateimatrix/quality_evaluated=false; готовый qualitycheckpoint не заимствовать.

- Q6 I2 promotion завершён: main795e0488, fresh ELFdb87, production receipt выше. AgentOps archive1155605B SHAb838b899a73e9bdecee326ef1d4501bc627bdd4912370fa6534d13ee34558976. Для source transfer использован diff от1114 плюс canonical archive manifest4963files вместо29MB по медленномуSSH; все source bytes/modes совпали. BENCH.bat CRLF является git archive export conversion, не различием CUDA/C++ source. Отменённый partial transfer удалён после проверки завершённого процесса.

- Q6 AgentOps run210934: D0/D1 оба parser-hold PASS,152.962259931→149.046093796s доtests-pass, ratio0.974397827694443. Тождественная application trajectory (кроме providerIDs) и finalsource;7turns/7tools/0argumenterrors. CPUtestfixture/bundle и sampling прежние. Это incremental exact gate, не новая полная3task quality оценка. Независимый source review critical defects не нашёл; benchmark README явно запускает signed arms, collector фиксирует performance_env allowlist и отклоняет serialization. Runtime candidate byte-identical квалифицированному native_mmvq.cu SHA4a2dc6aa0a2872907287054b1e116368735e942da4ab5e35c825a5f04a45dbc1.

- Q6 model run203150 завершён: D0/D1/D1/D0,40requests, tokens/finish/resume/MTP совпали между всеми arms и I1 reference. C04 TG11738.65→11328.40ms, −3.494865%; wall14687.326→14266.683ms. Append32 TTFT1165.126→1168.642ms: prefill gain не заявлен. Те же15887slots,26472CPUexpert jobs/staged0, sampledVRAM variation<100KB. Rawarchive222727B SHAdfc22a6d227a3e1d38c0f58938c6f4e543ef46063a0dd72ebb5269f549ffd5ea.
- Q6 committed-state run205746 PASS: H0 hash-off/Q6off, H1 hash-on/Q6off, H2 hash-on/Q6on. Все10requests каждого arm совпали по tokens/protocol/MTP, H1/H2 canonical committed state identical:40owner records +10tails,48GDN/16QSA slots/request, activeKV и draft valid prefix. Moving pooled spare содержит возможное rejected future state и обоснованно исключён; authoritative completed pools включены. Diagnostic ELF50f23cb1, kernel archive7f4913f6 bit-identical perfELFdb87. Диагностические native-protocol timings НЕ являются performance. Archive81885B SHA3317239d826a3e81d8e93d52a2ce8b5c7de2de5a0cc55fc6abb68c7d10616db4. Lease/job0, I1restored.
- BF16 attribution: K2560/N512/W2 router7168calls/403.768msunion и indexer1792/99.478ms; combined500.435msunion (10.13% старой tracedTG). Adaptedalpha/beta всего20.322ms (0.412%). Наблюдавшийся dispatch stock multi<256,2,true>; existing rows<256,2,4> скрыт за global MMVF_ROWS+T2_EXACT. Нельзя включать globalflag и приписывать все эффекты одной форме. Discriminator6actualmatrices15MiB; bounded GGUF/pack equality PASS, manifestfbfd83b4. V1 host probe failed ADL std::quoted collision; v2 renamed helper only (patch458550eb), build pending; GPU ещё не запускался.

- Q6 signed-unpack run201858: devices0/2, по1728strict cases +1168graph-slot checks PASS. Actual24Q6 tensors, synthetic Q8 activations. W2 graph signedR2: QKV ratio0.8581/0.8642, Z0.8659/0.8656, QSAQ0.8438/0.8421. SignedR1: smallKV0.8498/0.8462, sharedGU0.8401/0.8389, QSAout0.8944/0.8935. Это component gain, не model speed. Lease/job0, I1 restored/auth/actual4b6f. Narrow serving patch03e31ca9fbfca6daabcd6c15d9131708271d08445b931899a0bb1df1aa20bcb2; ELFdb87a7c7d1cd2f85e65bf34b42398c361eccf64d79e1fb1fc3b3cc5890ae52ef; probe43dac9919d61bb8347c31112c52e049975d50fd7a265bcc32b188dcaf458d36b. Build98.33s. Model-screen-v1 остановился доGPU из-за отсутствующего inventory JSON в probe bundle, восстановил I1; tools-v2 сохранил все проверки и добавил missing dependency, pre-lease verified302131200B. Screen-v2/run203150: policy off/on1728+1168PASS, ABBA pending.
- Memory dry run201153 / ELF8ccd33f8: ledger1/exact0, I1 flags. Все10request outputs/protocol/MTP совпали с I1wide reference. Actual prefill2392/2392/2392/2390MiB, count-only owned estimate2418MiB +64margin=2482MiB против secondary3143MiB. По одному admission snapshot eachsecondary +661MiB room, projected slots4004→4300/3992→4297/3620→3923 (+904 total), фактические15887 НЕ изменялись. Late allocations after loop attach→warm222/332.125/322/330MiB. Reserves1600/2300 не снижены. Lease/job0/I1restorePASS. Receipt archive26992B SHAbed6df60c8f4408458de508b370d2375889c59865808245fe0d30eb6855ea3e1.
- Exact gate усиление: прежний STRATA_STATE_HASH находится за обычным T1 branch и не исполняется serialLOOP. Lab-only LOOP state fingerprint prototype e8888fb6 подготовлен для owner/repeatedGDN/QSA, PLE/index state, active authoritativeKV и tail/draft; review/build/hardware пока pending. Output equality и MTP equality сами по себе не называются прямой hidden-state проверкой.
- HC W2 paired-down probe869a8a78:41 paired downCTA вместо82, прежний320upCTA, grid402→361, dynamicLDS10240→20480. Norm/up arithmetic сохраняются. Probe only/serving unchanged; actual52.8MB originalBF16 slice plan, noGPU yet. Reject при spill/resource regression или отсутствии full-kernel gain, не повторять прежние WPE/UPT negative loops.

- Q6 dense discriminator: buildca3e8ab4/probe6109b935;24 actual UD matrices302131200B, synthetic activations Q8_1, frozen manifest4128eb78. Run200238: both enabled/default-off864strict parity +584graph-slot checks PASS. X/R1 W2 regressed1.28–2.05x across6shapes; не продвигать. W1 улучшение не является решением: в natural decode все31776 normal dense Q6 calls были W2. ActualHSACO: stockW2R1 VGPR32, XW2R1 VGPR28, обоим spills0/private0; spill hypothesis отвергнута. ISA X выполняет8dot4 вместо4 и иначе располагает loads/waits; это scheduling hypothesis, не measured stall attribution.
- Q6 row discriminator run200706: devices0/1, по1728strict cases +1168graph-slot checks PASS. X/W2/R2 против stockR1: graph QKV0.8627/0.8675, Z0.8676/0.8680, QSAQ0.8508/0.8508, QSAout0.9600/0.9606. SmallKV1.238, sharedGU1.219 — проигрыш, исключить из будущей narrowpolicy; R4хужеR2. No model gain/promotion claim. Оба leases exit0 и восстановили I1 actual4b6f/healthy/auth smoke. Hardware archive85843B SHA888bff51fa0ba071eeea8dd9de9d8da18164ce311744adc091240c36aa3c02ae. Следом один presigned integer-unpack prototype из existing Inkling helpers; сравнить дешёво, затем narrowW2 modelABBA.
- Memory ledger v2 root reviewed: patch907d09de3524b8a6a0058f38762b458e74e368632ce0bf563641f62e127ac095, defaultoff, original admission unchanged. Exact-secondary rejects ANY KV_STAGE_OWN presence; same-sample projected prefix; snapshots after eager captures and first warm6K; first diagnostic excluded from speed. Existing1600/2300/window/pipe reserves сохранены. Build/dry gate отдельно от Q6, никаких новых slots или speedup пока не заявлено.
- Production I1 deployed: main1114d87b, fresh-source archive SHAce43db481cc8396b4c33553e142331d839dc49b71621b2cabefdfdedc417c35a, build26.19s, engine bit-identical4b6f. CPU CTest3/3 и новый CPU probe27cases PASS. Cutover v3 exit0; rollback Compose сохранён. Первая detached-обёртка имела syntax error до действий; v2 дошёл до успешных API checks, но final /proc/exe read без sudo получил PermissionError и штатно восстановил B3 с auth smoke. v3 меняет только это чтение на разрешённый sudo, все гейты сохранены; окончательный cutover успешен. Эти operational errors не являются engine/quality failures.
- C04 iterative AgentOps run192830: B3_AL43/43 за159.115236910s, UD_SL+wide43/43 за147.576514538s (−7.25%), оба6turns; tools9/7, argument_errors0/0. Это отдельная legacy function-implementation fixture, не четвёртая repository regression. Original43-case oracle и prompt byte-for-byte; full golden integrity gate PASS. Root проверил обе реализации: пустой/whitespace→[], ASCII digits, endpoints/descending/malformed handling корректны; ограничение10000 в исходнике является обещанием о valid inputs. UD не обходил tests. Успех iterative loop не стирает one-shot41/43. Job/lease0, f633 restored/healthy/auth smoke. Не складывать aggregate3tasks(wideoff) и этотcase(wideon) в новый якобы однородный benchmark.
- Wide-dequant run191629:360synthetic bitcases PASS, actual-model W0/W1/W1/W0 exact tokens/finish/resume/MTP all4. Q6 large-shape micro5.843→0.130ms (~45x kernel, не model). Model mean PP2413558.6→2933.45ms (−17.57%), PP614417774.65→17017.8ms (−4.26%), live append32 PP1784.9→1163.9ms (−34.79%), correct lookup wall2216.337→1595.226ms (−28.02%), remount32wall2385.692→1768.604ms (−25.87%). TG493tokens11692.2→11595.05ms (−0.83%, отдельный decode gain не объявляем). Исходные веса/placement/HBM не меняются; в кандидате включить existing STRATA_DEQUANT_WIDE=1. Archive53902B SHA45d9ff75fc571574f366818f4a92fdc16301b381397ab7235ed3d153c861b731. bench/analyze_wide_abba.py воспроизводит расчёт; historical wire проверяет read_n при выполнении, но не сохраняет поле в JSONL, поэтому analyzer проверяет protocol-pass и доступные поля без подделки raw data.
- Пользователь подтвердил root/package access на MI50. Для GPU остаются обязательными существующие lease/restore и automatic recovery; установка пакетов не требует повторного разрешения. Повторный RECON перед каждым lifecycle, без параллельных GPU experiments.
- Полный long-context gate185529: PP10K24058.4ms,64K107074.9ms,128K209229.3ms,256K424720.1ms (~617.2tok/s на256K). Все четыре cold-prefix retrieval и пять live cached additions4096/512/405/141/32 + remount32 дали правильный ответ, exact resume/read_n; LoopT2/MTPW2/context393216 сохранены. Это тёплые веса и холодный prefix, не cold SATA load и не полная393216 evaluation. Все10 semantics PASS; job/lease0; исходный f633 production восстановлен. Archive29247B SHA82ba1773c5986dd380fd83563f94435740d592e6130e873d844b923d95b766e9.
- Natural profile analysis-final.json SHA88f8b20be1763d31081e7f3dcbad938c7a33b586388c07ce4fa5c072bffd2bef: PP scalar Q6 dequant278calls/636.129ms,17.54% traced PP241; normal dense Q6 decode31776calls/982.520ms sum/951.426ms union; HC785.064ms sum/761.936ms union. Trace adds13.18% TG; sums не causal wall fractions. Existing STRATA_DEQUANT_WIDE first discriminator: нулевой дополнительный HBM, неизменные веса. Probe built3.07s, SHA2344f33e08ec423d23f07cde7aa746dc6034f7ce6c50ee1208d866460252faa4; engine4b6f unchanged. Wide ещё не квалифицирован. Single general готовит отдельный actual-payload dense Q6 TraitsX micro на NC, без MI50 activity.
- После natural profile приоритет уточняется по времени, а не количеству kernels: routed SwiGLU + весь generic Q8 quantization inventory дают loose ceiling86.10ms из4938ms decode (<1.75%); хвост fusion не главный bottleneck. Проверяемые следующие варианты: existing Q6KTraitsX для non-head dense W1/W2 (сейчас X специализация только head; та же integer arithmetic, нужны real-weight parity и paired microtimings); secondary exact scratch price с dry ledger; подготовленный direct-resident IQ3 MMQ subset. Возможная shared Q6 gate/up pair — только после shape attribution. Ни один из этих новых профитов пока не измерен.
- Natural profiler v3/184621: trace завершён без диагностических STRATA_VERIFY_PROFILE/PREFILL_TIMING; before/traced/after C04 cap192 exact по outputs/finish/resume/MTP. Wall7937.897/8563.954/7943.331ms, около7.9% instrumentation overhead. v2 подтвердил обязательность ROCP_TOOL_ATTACH=1; v3 использовал этот флаг. После успешного after ROCprofiler destructor не смог удалить root-owned /tmp/rocprofv3_attach_7.pkl (helper запущен UID0, engineUID1000), поэтому job/lease1. Это SDK cleanup failure, не доказательство model instability. Production f633 restored/healthy/auth smoke PASS. Следующий attach helper запускать тем же UID1000. Raw archive9,619,383B SHA7c8b8a4b67661ee5b1628972768cac26e15045eebdb37e7e41a3b15e220fbbe0; все3 попытки сохранены, offline analyzer отделяет union wall от сумм перекрывающихся работ.
- Memory discriminator audit: --expert-cache3300 задаёт3300×max_blob budget, а не3300 фактических slots; primary UD реально4271. Full owner payload10.547/14.587/14.111/13.074GiB, текущий полный fit не доказан и одним увеличением primary cap не достигается. Q5 MMQ освободил248MiB/GPU, но cache counts не выросли. Flat secondary prefill reserve3143MiB; source estimate exact owned+margin2482MiB (−661MiB/secondary), runtime ledger ещё не снят. Reserves1600/2300 не уменьшать. LoopRows owner1≈840MiB включает640MiB anchors,160MiB previous message и40MiB scratch; anchors нужны residual arithmetic, не считать их удаляемыми low-rank hoisting.
- C04 iterative follow-up frozen отдельно от прежнего3-task benchmark: archiveSHAa10dfd218309a6227d4e93f21414328e2cf692b704b403d45381f6a136807439, bundleSHAa18ebe0d277944c040c3b1edce62c8185f917385bcc1ca518a766d830fc0980c. Старый oracle byte-for-byte,43original cases, reference только offline qualification, model-visible stub. На MI50 тот же immutable CPU image: stubFAIL43/43, referencePASS43/43. Модельных прогонов ещё нет; B3_AL/UD_SL driver подготовлен. Eventual iterative PASS не стирает one-shot41/43.
- Все прежние журнальные строки с «активный/готовится/ещё выполняется» ниже являются историческими снимками. Актуальный lifecycle указан в верхнем разделе и новых receipts.

- AgentOps checkpoint screen завершён: B3_AL/UD_AL/UD_SL каждый PASS3/3. Суммы tests-pass:652.249/471.626/484.874s. Slider относительно B3 −25.661%, относительно UD alesha +2.809%; это checkpoint+runtime E2E comparison, не чистый TG gain и не статистическое доказательство преимущества slider. По задачам slider157.478/162.265/165.132s, alesha164.314/185.980/121.332s. Root просмотрел все6 UD patches: реальные исправления функций, без обхода golden tests. Frozen bundle/sampling/limits/image/checker совпадают. Native one-shot C04 остаётся41/43 на UD; ограничение качества явно сохраняется. Raw archive SHA6183b5d3ea7d5761860276ee4811939807cde2d199a289bda67743934eae6799; compare outputs b3-vs-ud-alesha-agentops.json, b3-vs-ud-slider-agentops.json, ud-alesha-vs-slider-agentops.json. AgentOps v2 job/lease0; f633 production healthy/auth smoke restored.
- Natural profiler v1/184044: bounded Q5 component запущен через image-native ROCprofiler7.14. HIP/HSA initialized, но finalization отказалась писать /app/.rocprofv3 под обычным UID и завершилась SIGABRT. Root остановил только подтверждённый own failed probe container; native model не запускался. Fresh v2 меняет diagnostic cwd на writable /trace, ждёт полного restore перед запуском. STRATA_VERIFY_PROFILE намеренно отсутствует: этот presence flag меняет fusions, его старые phase sums не являются natural graph attribution.
- Long-context harness reviewed: all five live append sizes, затем один remount32; его PP/TTFT включает новый full snapshot save. Pinned oracle manifest SHAe8c653ffb8f177f4293d7c7a5611eaf1ad441704b6b3666fa30f53dfeb296761. Checks INFO loop_passes2, read_n, exact expected resume, live/remount outputs/MTP, strict JSON oracle; semantic failure даёт ненулевой exit. Полный gate требует4 context sizes и10 semantic checks. Первоначальный прогноз equal-length snapshot→append0 оказался неверен: conversation_prefix уже отвергает n>=prompt.size(); ложная гипотеза не используется.

- AgentOps v1/180144: B3_AL прошёл 3/3 frozen repair tasks: parser-hold 241.528s, tokenizer-spans 227.441s, runconfig-atomic 183.281s до tests-pass, всего 652.249s. Root проверил patches: исправлены функции, golden tests не менялись. Переход к UD_AL остановился до model launch на bare socket bind после закрытого HTTP server (Address already in use); активного listener при последующей проверке не было. Lease восстановил исходный f633, healthy/auth smoke PASS. Это orchestration failure, не отказ модели. Fresh agentops-model-v2/181549 повторяет только недостающие UD_AL/UD_SL с SO_REUSEADDR для preflight, теми же budgets/fixtures/runtime; активный GPU lease. UD_AL parser-hold уже PASS за164.314s, остальные результаты ещё не завершены.
- Long-context fixture v1 frozen: exact 10240/65536/131072/262144 tokens, SHA d91d812ef31cce4e21b794d3f93e5e02e03e1f9c812048adac7f2109b67cf170. 64K — оригинальный I08; 128/256K сохраняют все original records и распределяют target revisions по контексту среди новых distractors. Цель retrieval/context/cache stability, не broad coding score. Harness long-context-model-v1 подготовлен на NC, hardware run ещё не выполнен.
- Direct resident UD MMQ: child подготовил ограниченный core/probe для IQ3_XXS GU + IQ4_NL/Q5_0 down (38/48 layers, 51/64 T2 visits), root прочитал wrapper/shadows/admission. Сохраняет исходную GGML tile arithmetic, последний128-row down stripe +96B guard в existing scratch; resident weights/cache layout не меняются. Core-only patch d544e479; full-model integration отдельным patch b36127e2, пока не применяется. HIP compile/GPU parity/perf ещё не выполнены, speedup не заявлен. Отдельный runtime-v2 build script подготовлен, не запущен во время timed AgentOps.

- CPU ABBA173343 завершён: все4 arms exact по tokens/finish/resume/MTP accepted/offered, включая live/remount. C04 mean TG25.74165→17.62495s (725 outputs; 28.16→41.14tok/s, TG latency−31.53%). Это прежний неправильный41/43 ответ, не tests-pass KPI. CPU jobs6.01s→11.98ms, run3.118→3.056s, staged CPU blob bytes≈44.8GB→0; VRAM/placement неизменны. Корректный lookup после append32 wall3.684→3.061s (−16.92%). Raw/analysis: artifacts/ud-loopfast-20261203/cpu-runtime-receipts.tar.gz и cpu-runtime-analysis.json. Lease/job0; production f633 restored/healthy/auth smoke PASS.
- Q5 ABBA174848 завершён на том же ELF, CPU role-view включён в обеих arms. Повторы каждой arm exact; Q0↔Q1 numerical. PP241 = 5.607→3.572s (−36.30%); PP6144 = 21.082→17.783s (−15.65%); live append32 PP2.635→1.784s (−32.29%), correct-response wall3.066→2.216s (−27.70%); remount PP2.862→1.954s. I01/I06 правильны и outputs совпадают между arms. C04725→493 outputs, все4 arms41/43: уменьшение общего coding времени не выдаётся за чистое TG ускорение/quality PASS. Expert cache15887slots и direct0/48 не изменились. Lease/job0; production f633 restored/healthy/auth smoke PASS.
- Настоящий AgentOps harness подготовлен независимо и проверен root на MI50: parser-hold/tokenizer-spans/runconfig-atomic, deliberate regressions реального d779 source, frozen tests5/5/6. Все reference PASS и все mutated FAIL. Bundle SHAe6d76348; pinned CPU imagee760829a; generated code только в ограниченном CPU Docker с immutable golden tests. Это mutation benchmark, не внешний SWE-bench. agentops-model-v1 запускает отдельные B3_AL/UD_AL/UD_SL arms с одинаковыми budgets, измеряя checkout→patch→реальный tests-pass. Текущий GPU lease занят этим screen; runtime deploy пока не выполнен.

- CPU role-view MI50 qualification: 84/84 bit-exact cases PASS (27 synthetic E1, 30 real UD/legacy-Q4 role payload, 27 synthetic E32; W1/W2/grouped32). Реальные IQ2_S/IQ3_XXS/IQ4_XS gate/up, Q5_0/IQ4_NL/Q2_0 down, cross-shard layer38, оба legacy Q4 down. E32 median W1 blob17.477ms→view5.220ms, W2 18.048→6.101ms; isolated CPU component, не E2E throughput. Исходные tensor bytes не менялись.
- Полный HIP build ud-loopfast-v1 завершён за188.99s: ELF SHA2564b6f791d7945464d06105a3b881e279370303de21a6be79efd3f39cfabd6436f. Pinned build image bccb7ee7, exact d779 source + independent-role-pointer patch + default-off gfx906 Q5 MMQ gate. loop_plan/loop_wave/conversation_validation ctest3/3 PASS. Runtime flags разделяют две оптимизации независимо.
- Q5_0 GPU microbench на MI50: same-code FP64 oracle relative error<=8.64e-8; zero-row и empty-expert PASS. 16 experts: quant+MMQ0.120640ms vs old dequant+FP16 2.127678ms при1 row/expert; 0.122079vs2.136638 при8; 0.652799vs1.394399 при80. Это resident component, не весь prefill. Q8 activation quantization численно меняет путь (relative L2 около0.00055 против FP16), требует quality gate. Lease173102 завершён0, f633 production restored/healthy/authenticated smoke PASS.
- CPU whole-model ABBA lease173343: C0 и два C1 уже завершены, последний C0 выполняется. Пока все tokens/finish/resume/MTP acceptance точны. Coding C04: C0 TG26.1229s, C1 17.7671/17.4828s при тех же725 outputs; PP около5.6s неизменен. Это ускоряет прежний ответ41/43, не квалифицированное tests-pass ускорение. Полные результаты фиксировать после обратного C0 и restore.
- Прогрев отделён от замера: первый warm-host6144 имел29,282 major faults и7.27GB disk reads; C04 всех завершённых arms имел0 major faults. P0 cold UD_SL38.65s TG нельзя использовать как denominator нового runtime-ускорения.

- P0 завершён: /home/radneon/strata-rd/qwen38-looped-20261201/mtp-serve-run-20261203-165720, p0-screen-v1/job.exit=0 и lease.exit=0. Исходный production ELF f633 восстановлен, healthy/authenticated smoke PASS. B3_AL, UD_AL, UD_SL прошли native protocol и exact live/remount cache gates. Инструментированный UD_SL_PROFILE используется только как профиль, не как clean throughput.
- C04 natural EOS: B3_AL 459 outputs / 10.2329s TG / 3.1909s PP; UD_AL 475 / 42.4586s / 5.4482s; UD_SL 725 / 38.6527s / 5.4367s. Это первый cold/order-sensitive discriminator, не warmed ABBA. В первом UD_AL наблюдались существенные SATA major faults; разницу UD_AL/UD_SL нельзя приписывать чистому эффекту адаптера. Cached append32: B3 1.370s TTFT, UD_AL 2.621s, UD_SL около2.598s. Точные rows и outputs в requests.jsonl.
- Frozen C04 quality (43 заранее существовавших case): B3_AL 43/43, UD_AL и UD_SL 41/43 — обе UD версии нарушают empty/whitespace-only→[]. Новый bench/ud_loopfast/check_c04.py сохраняет frozen checker SHA и hashes ответов. Это одна coding задача, не полный AgentOps и не интерактивное tests-pass время. Slider пока не доказал преимущество.
- CPU bottleneck: C04 UD_AL jobs21,490.07ms + run2,564.30ms, staged37,673,164,800 bytes. Существующий role-view принимает только Q4, IQ/Q2 маршрутизируются через allocation/thread/memcpy blob. Предложение independent gate/up/down pointers сохраняет AVX dispatch и FP32 arithmetic, включая Q2_0 down при blob=nullptr; opt-in STRATA_LOOP_CPU_ROLE_VIEW_IQ. MI50 base/candidate ExpertPool собраны из exact d779 archive; 27 synthetic E1 W1/W2/grouped32 случаев bit parity PASS. Реальные payload/E32 ещё проверяются. Переноса в production нет.
- Prefill bottleneck: production ELF не содержит MMQ type6 Q5_0 (STRATA_ORCA_Q4KS_MMQ=OFF). 20 физических слоёв UD имеют Q5_0 down; pair-level fits заставляет и gate/up идти через dequant+FP16. Это 28 из64 логических visits. Отдельный opt-in Q5 MMQ probe готовится; его numerical отличие и изменение allocator (Xs/Hh при исчезновении fallback) нужно измерять раздельно.
- Direct resident MMQ в P0: 0/48. Hard guard поддерживает Q4 layout; простое расширение enum небезопасно из-за tile geometry и K640 overread. Не маскировать эту проблему включением Q5 staged MMQ. Приоритет первого discriminator — Q5 fallback, затем direct layout по новому профилю.

- P0 assets PASS: весь slider FP32 payload SHA256 43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81 проверен на MI50, 863/863 tensors конечны. Новый отдельный native pack assets/ud-original-hc194-pack содержит 194 оригинальных BF16 HC, включая два output HC из pinned Qwen 812d96e1 через HTTP206 Range. Все 194 payload проверены SHA после записи; GGUF и 56,177,459,200 bytes routed experts не изменены. Из остальных conversion 264 exact и 2 rounded (PLE conv F32→F16, PLE value Q8→BF16), это явно не заявляется original BF16.
- Tokenizer vocabulary/merges/special IDs UD и B3 совпали; chat template различается. Pack использует оригинальный UD template. N-gram и MTP переиспользованы; новый backbone не заимствует ablated B3 dense projections. Пакет python3-regex установлен на MI50 по явному разрешению пользователя, без обновления ROCm/системы.
- Начат p0-screen-v1: B3_AL / UD_AL / UD_SL / UD_SL_PROFILE, один неизменный qualified d779 ELF, прежний profile, split10,23,36, 393216 capacity, PP4096, W2. Это protocol/quality discriminator и диагностический профиль, ещё не AgentOps tests-pass или promotion. Native code benchmark: bench/ud_loopfast/native_screen.py; pack preparation: bench/ud_loopfast/prepare_pack.py. Логи переживают SSH в /home/radneon/strata-rd/ud-loopfast-20261203 и last-run каждого lease.
- Подготовительные launcher ошибки сохранены с явными именами; пустой запуск и SyntaxError не считаются успешной сборкой. pack194-build.exit=0 подтверждён только вместе с реальными index/dense/receipt/SHA256SUMS. GPU до первого p0 lease не занимались, production оставался исходным.
- RECON подтвердил текущий main/prod d779; старый локальный main отстаёт, работа начата в новом worktree. SSH git fetch по ключу не прошёл, read-only HTTPS fetch main прошёл; это не меняет состояние production.
- Независимый slider audit не нашёл schema blocker. Merged v3.1 — continual training merge, не заранее сложенные pass/rem factors. Native loader уже специализирует T2 slot0. Header PASS не является payload/quality/performance PASS.
- bettercallcaleb/gguf-loopadapter — donor shared-storage/logical-views механизма, но наблюдённая реализация имеет другую Qwen3.5 geometry и не квалифицирует наши MTP/multi-GPU пути. Не переносить её геометрию слепо.
- Ни одной новой модели/оптимизации в production на этом checkpoint не продвинуто. Последующие результаты дописывать здесь.

- **Stage-II PP lifetime: исправлен второй ошибочный edge-case harness до включения кандидата.** Run222334/H0 выполнил все15 запросов; append4096 resume2048 и full live reuse resume6159 прошли. Последний запрос равной длины к parked snapshot вернул resume0: src/core/conversation_cache.hpp::conversation_prefix специально требует saved_n<prompt_n. Это не поломка snapshot и не свидетельство против runtime. V3 сохраняет все15 проверок, заменяя только неподдерживаемый equal-length parked remount на remount+1 token (resume6159/read1); одинаковые outputs/MTP/state между H0/H1/H2 остаются обязательными. Candidate ещё не запускался в v1/v2. V2 job/lease1, I3 actual cf170/healthy/auth smoke восстановлен. V3 bundle9703B SHA4cdc5cf5251ef7ac970ad60c57bbde397fac21c7996b0b8b1961f5ca48f3c85c, wire9e5ccca829c7c758452e30e9973fb6a378c5fc03e715f1ab877115f926cda82f; PID367833/run223334. Пока активный diagnostic, никаких claims скорости/fit.

- **Stage-II PP lifetime, hardware PASS, но не production optimization.** V3 run223334,15 requests H0(hash0/lifetime0),H1(hash1/lifetime0),H2(hash1/lifetime1): все45 outputs/protocol/MTP совпали, первые10 каждой руки совпали с I3 reference;60 owner canonical fingerprints и15 tail fingerprints H1/H2 равны. Это включает append4096, live equal-length reuse и parked remount+1; STOP на железе здесь не испытывался. Lease/job0, I3cf170 healthy/authenticated smoke восстановлен. Repeated actual free delta по owners:2388/3262/2622/2462MiB, всего10.482421875GiB, неизменна за14 retire/13 recreate. Median retire101.766ms, recreate235.478ms; ranges98.957–178.852/218.243–259.831ms. Все timing диагностические, не clean E2E claim. Полное уничтожение/создание PP добавляет примерно0.34s на ход, поэтому не продвигать эту форму в прод. Она доказывает физическую lifetime-возможность, но не full expert residency и не decode gain. Следующая архитектурная гипотеза — reuse/loans вместо повторного создания, с отдельной ценой refill/placement и качеством. Raw88371B SHA25a08481a70a1fe07bc789c06ce1f8c9dca139bee3f22e8a693df4dca02915af, analysis pp-lifetime-state-v3-analysis.json.
- **Exact-secondary admission перенесён на published I3 и собран.** Неизменный host-only patch907d09de поверхgenerate39b0, итог8c5fb79; build17.983s, ELF9c6cfab349e48921d310c35a444937ebe126a8736fd8d776a44c7c5c31a40dbc, kernel library6a14e454 идентична I3. Активный E0/E1/E1/E0 screen PID375189: только STRATA_UD_SECONDARY_OWNED_EXACT меняет estimator admission, reserved1600/2300/window96/owned4096/weights/profile остаются. Это numerical placement, не exact arithmetic. Ledger-only initial6K request исключён из timing. Никакой PP lifetime интеграции в этот ELF нет; эффекты не смешиваются. Если будут ускорение и достаточное качество — отдельные AgentOps/256K, прежде main/prod.

- **Exact-secondary admission: ABBA завершён, speed gate смешанный.** Run224351, E0/E1/E1/E0, job/lease0; I3 actual cf170/healthy/auth smoke восстановлен. Slots15887→16791 (+904), owners4271/4004/3992/3620→4271/4300/4297/3923; reserves и checkpoint неизменны. Повторы внутри руки output/protocol/MTP exact. Correct cache-live32 same16tokens: PP1159.15→1107.25ms, TTFT1162.724→1111.340ms, wall1564.337→1482.599ms (−5.225%); parked remount wall1747.130→1658.391ms (−5.079%). C04 output493→526tokens: PP2937.75→2781.90ms, TG10687.30→11145.95ms, wall13625.557→13928.331ms (+2.222%); throughput46.130→47.193tok/s не означает ускорения задачи. CPU distinct26472→20025 при разной trajectory; нельзя трактовать как чистый effect per same token. Mean verify39.140→37.734ms. Production promotion false; следующий gate — paired3-task AgentOps, затем256K только при перспективном результате. Raw64660B SHA08abc004659f62581e6760b26f26ae51ff7f170c0d1711d3664a3e9c0a270fd9; analysis e45e75caf74bfe392d3d9c5395f8a0bdae5e719b671253e605a93ee3af9ac9ad.
- **GPU0 helper: isolated discriminator собран на published I3.** Build22.063s; serving ELFcf170 и kernel6a14e454 остались bit-identical I3; отдельный probea5993aef43944676790d8ab0c0d6dadb065c1e784a0a7f40ccade32c724f52a4. Patcha9f638f353041a22606878c76bf9457edcdca5af988f080a39ca86aa89f0e7c8; defaultOFF CMake target, runtime не изменён. Два actual original UD fixtures: layer12/IQ3_XXS+IQ4_NL69640192B SHA cfb1ad83aaf3a21be37b2b4e3272e73c6324500f0cab818e04fd58b66d1686ec; layer24/IQ3_XXS+Q5_0 76193792B SHA08d8db5436eaccd91b856eeb765e7304bea7782aca9af9b660f4d3e783d0773b. Веса заранее resident, измеряется activation/output/metadata roundtrip, без weight streaming. Root I3 lease PID386305, micro bundle4908B SHA95f9c795f7fc23096d82b2e9646f3527e3901fa3bcf070c4dba9bbf7d6259f7e. Измерение без front-graph contention; даже PASS не является model/E2E/full residency claim.

- **GPU0 helper component PASS / still no E2E claim.** Run230048, job/lease0, I3 restored. Actual fixtures layer12(owner1) и layer24(owner2), W1/W2,1/2/4/10 misses, W2shared/distinct IDs,32rotations: same-type GPU outputs strict bitwise, poison/canaries PASS; peer capability+bidirectional data probes PASS. HIP0→BDF05:00.0, HIP1→08:00.0, HIP2→0b:00.0 подтверждены, что связывает эти owners с SDK profile. W2/distinct2 misses: local75.828/82.280us, full peer126.377/129.871us; W2/distinct10 misses183.607/227.781us→288.745/330.171us. Pinned-host roundtrip медленнее peer. Все weights заранее resident, synthetic deterministic activations; production ExpertPool и simultaneous front graph НЕ сравнивались. CPU-vs-GPU numerical diagnostic nrmse0.01031–0.01183 при тех же bytes; это не quality score и не exact CPU-replacement. Next discriminator должен проверить actual CPU-pool/graph/overlap, а не объявлять offload автоматически быстрым. Raw76702B SHA922c2e681e4535f571ed5724545fdff48622b2c3101d5708900adc8569eaf4ae; analysis c341626a053c0a2a6439beda74ff504259e1b6a53fd26200146abc81293c2baf.
- **Numerical memory candidate real AgentOps запущен:** PID388734/run230233, E0/E1, frozen parser-hold/tokenizer-spans/runconfig-atomic, same seeds/limits/tools/golden tests, secondary flag0/1 only. До завершения не выполнять на MI50 сборки/fixture extraction/другие GPU workloads. I3 restore lease, production promotion false. HC down-only discriminator meanwhile подготовлен на NC с I3 restore и проверенным unchanged fused_gr.cu74a4de3a; bundle5315B SHAbaadf638332021c37a628cf59515646927c2f41e5535049080425be1f8bec423, не запускался.

- **Exact-primary source discriminator принят root, аппаратный запуск pending.** General artifact34783B SHA728f88f1ad5730931d965436ba2d9c88bffa275d08e661f136d1a12939c1e6ff, combinedpatch e6fd0e93228d2feaf5521e65a0865d83042c3381a0aadf3a5920868fbc0d3709. Оба cuda free samples снимаются после Session/weights/drafter, до PP init/attach. New flag использует exact owned price в initial max_blob clamp и fresh mixed-size ceiling через min, без повторного вычитания из уже уменьшенного budget. Preserves reserves1600/2300, split10/23/36, profile, native kernels, explicit ALL_RESIDENT0. Secondaryflag0 обязателен; три независимых arms3300/primary0,5120/primary0,5120/primary1. Старый ledger replay4271→4929→5120 — только prediction; integer max_blob rounding оставляет6.25MiB над full owner0 payload10800MiB. Нужны новые actual allocator samples и context gates.
- **Root усилил physical proof, не меняя admission/compute.** После candidate5120 blocking fill добавлен full xcache.verify_slot readback каждого payload с memcmp исходного srcp blob, startup-only. Stack primary-readback.diff ec0baa006b3999069a0bee1da58dbe703279b28fb8305a4d74381f6e72415a00; finalgenerate847f9b65d50fdd220a2c1dd79af5cf217f159d4edd2f1164e8bc9fd357e344b3. Ожидается5120 slots/11324620800 verified bytes; пока это gate, не выполненный PASS. Buildinput10745B SHA6103f55ba111cad2e17bd60406aa5d5a7873010ef67216303885bd2c55cd3fd6; builder9590708e8197c39226aee53b767bf205818235d4b4af1f6e81348fb44a3789f5. Model harness9590B SHA8ada6c61fc34eb3d48ddea8f736efab0e03457b3d5d80e7a3c36e989af8b0f87. NC AST/apply/byte parity PASS; HIP build/GPU pending до завершения active AgentOps.
- **Текущий frozen3-task I3 контроль обновлён hardware:** run230233/E0 все3 tests-pass, parser144.266849s/tokenizer150.576810s/runconfig150.921946s; sum445.765605s,7/5/12 turns,7/6/12 tool calls,0 argument errors. E1 parser прошёл152.386610s (+5.63%), остальные задачи ещё active. Не объявлять winner по незавершённой паре.


## Stage II — E1 semantic rejection; primary physical audit; arena/HС discriminators

- Secondary exact-owned E1 (+904 resident experts, 15887→16791) ABBA улучшил одинаковый корректный append32 wall на 5.225%, remount32 на 5.079%, но C04 trajectory изменился и wall ухудшился на 2.222%. Реальный AgentOps run230233: I3/E0 3/3, 445.765605025s; E1 2/3, runconfig-atomic не достиг tests-pass за те же 12 turns. Два успешных задания E1 медленнее контроля на 5.628%/2.392%. Кандидат отклонён, лимиты benchmark не меняются. Job/lease1 — semantic gate, восстановление production I3 PASS. Sanitized receipts R/memory-i3-agentops-v1-receipts.tar.gz 3625142B SHA256618a3c5cf308b5e7e1463e53004169e763d114e6846c49276328ed43874a7008.
- Primary exact-owned: отдельный кандидат CLI3300/flag0→CLI5120/flag0→CLI5120/flag1, secondaryexact0. Build84.197s, ELF63107794808a8ea2155e8d238e266abe1bca9370d061dfff16ee04d87fafa438, kernels bit-identical I3. В flag1 добавлена физическая проверка всего payload5120 slots/11324620800B, не только metadata/первого slot. Первый model screen run233255, PID406436; результаты pending. Это owner0, не full model residency; ALL_RESIDENT shortcut остаётся0.
- GPU0 helper component run230048 PASS: original L12/L24 routed expert blobs, W1/W2/m1,2,4,10, P2P bidirectional sentinels/bitwise local-vs-helper outputs. W2 distinct m2 local75.8/82.3us, peer roundtrip126.4/129.9us. Существующий host_callback является GPU relay, а не production CPU pool. E2E выводов нет; general готовит реальный 15-workers+host ExpertPool comparator и single-device graph arm. Receipts SHA256922c2e681e4535f571ed5724545fdff48622b2c3101d5708900adc8569eaf4ae.
- HC down run232755 завершился до GPU арифметики: 4 down matrices25MiB не превышают4×фактический L2(8MiB). Это не kernel correctness/perf failure. v2 использует6 разных оригинальных BF16 matrices, rotation37.5MiB, unchanged4×L2 guard, payload79298560B. Host syntax/apply checks PASS; patch ef0e8fa291ead6b7b58200bd2e25d9e1341024ef83b3c7e0565e4d3e035da729, fixture plan7802a05dd072c2d398ecfb0370ac45869d86edcbe8e23afcffee45e049e16e47. GPU pending.
- Arena512+parallel refill перенесены на I3 с сохранением всех production optimizations; старые CPU-short/wide-LoRA/HC/COW экспериментальные изменения не импортированы. Восстановлен точный pre-refill header из pinned v5 provenance, затем refill patch. Host tests реального helper + ASan/UBSan fault injection/owner joins PASS. Combined patch93648e1095891718fdeb1cbd961e0272171d447164dc3846a8cd11c84fe316ba, build inputs c2afaab29b5ae99ea8e8fb22341b3c2e096c5cd867ac91078543eb4211f51c3f. GPU и качество pending; B3 gain не переносится на UD.

## Stage II — завершённые discriminators и следующий quality gate

Текущий production baseline по-прежнему I3 `3305e9e1`, ELF `cf170ae0577f7eb22601b884ae606d1a02c83e5ac7bd9237ff59cea25846a71f`. Ни одна новая политика placement пока не продвинута.

### Arena512 + parallel refill на I3

Изолированный rebase собран: ELF `c74c21f80963d2e046c93524d913d919fc2077fa90f7bee541ed09e6b261b8fd`; kernel library побитно совпадает с I3. Host helper tests и ASan/UBSan PASS. Модельный screen `mtp-serve-run-20261203-235405`, C0/V2/A0/A2, job/lease 0, I3 восстановлен.

- Физические slots arena: [5120,5025,5054,4683]. Из них 1667 постоянно заняты scratch; эффективные decode slots [4678,4629,4641,4267] = 18215, на 2328 больше 15887 I3. Не выдавать 19882 физических slots за доступные decode experts.
- Верификация временно вытесненного payload и четырёх residency maps на startup/finish PASS. A0/A2/V2 дали одинаковые outputs/protocol/MTP. V2 имеет readback overhead, его времена не являются performance результатом.
- Refill 2677 slots / 6,109,030,400 bytes: serial 2088–2110 ms, parallel 587–616 ms.
- Одинаковый правильный append32, 16 tokens/MTP7/8: C0 native-protocol wall 1573.110 ms, A2 1316.817 ms (~−16.29%); TTFT 1170.488→973.328 ms. Remount32 1752.832→1495.900 ms (~−14.66%).
- Long I06 wall 17428.314→18008.768 ms (~+3.33%): большая PP ещё платит цену borrowed cache/refill. Это single pass, не ABBA.
- C04 изменился 493→480 tokens, поэтому его wall/TG нельзя считать exact speedup.

**Arena quality gate REJECTED.** Парный реальный AgentOps C0/A2 `mtp-serve-run-20261204-010137` завершён: C0 3/3 tests-pass, 143.675032/149.746670/150.300072s, сумма443.721774s. A2 2/3: parser213.076532s (+48.30%), tokenizer132.161062s (−11.74%), runconfig исчерпал неизменный лимит12 turns без tests-pass (129.396818s). Tool argument errors0 в обеих руках. Отличаются траектории/финальные patches; более короткий незавершённый runconfig не считается ускорением. Job/lease1 отражают semantic gate, а restore успешен: actual ELFcf170, health/authenticated smoke PASS. Не продвигать arena в прод; дорогие256K и canonical-state квалификации этого кандидата отменены, подготовленные harnesses сохраняются для следующей обоснованной версии. Bundle `feae8220adcd385686f4fa8c718f1f4a58c890c9609dceb61514118aeb86f70b`, driver `d378ba0d90ef407112c47f2201408b4232c3cdece77c62e22d509be4b7561871`.

### Primary exact-owned: физическое доказательство ограничено owner0

Screen `233255` C0/P0/P1 завершён и прод восстановлен. P1 реально загрузил и прочитал обратно все 5120 owner0 experts / 11,324,620,800 bytes. Это не full-model residency. При том же контексте и резервах baseline/p1 одинаковый append32 native-protocol wall 1559.350→1553.473 ms (−0.38%), remount −0.26% — нет практического сигнала для дорогой квалификации. C04 trajectory другая, raw сравнение не является выигрышем правильной задачи. Archive `primary-i3-model-screen-v1-receipts.tar.gz`, SHA256 `5af131b8fa87da6c42c842e536b0449f2514f745278bbb8d81fbc5931435741d`.

### HC paired-down: reject

После исправления недостаточного rotating working set (6 исходных BF16 fixtures, down37.5MiB >4×8MiB L2) run `234913` прошёл 144 strict parity +48 changed-graph checks на GPU0 и GPU2. Но paired/stock graph: 33.650/27.525 us и 33.702/27.392 us; кандидат медленнее на22.25%/23.04%. Stream также медленнее. Фewer CTAs не равно быстрее; причинную долю occupancy/register pressure не измеряли. Не интегрировать и не тратить дорогие E2E на эту форму. Archive SHA256 `0b8f28a14f49d6d037c6b76e694efc9ccfc693224e221f7478143fab36dff9d7`.

### GPU0 helper с настоящим CPU ExpertPool comparator: компонентный PASS

Run `235120`: реальные IQ3_XXS GU + IQ4_NL/Q5_0 down blobs, 32 rotation, W1/W2 shared/distinct, 15 workers+host как в production. W2 distinct m2 CPU callback290.326/304.742 us, GPU0 host relay165.704/165.651 us, peer125.408/129.755 us. CPU explicit roundtrip423.751/440.911 us; не приравнивать его к текущему mapped-doorbell path. Graph compute выигрывает только ~1us против stream.

GPU helper/owner/graph/P2P побитно совпадают; CPU role-vs-blob и транспорт совпадают. CPU↔GPU numerical NRMSE до1.2814%, Q8_K block256 signed-F32 activation против GPU Q8_1 block32 FP16-scale и других отличий арифметики. Это не quality qualification. Synthetic input, нет GPU0 front/MTP contention и настоящего owner credit protocol. Archive SHA256 `47e782c1e730f56ac57bcce6d865e5171fa2f2b324bfe52a72dd1be977cbeebd`.

Независимый source audit подтвердил: `Verifier::service→drive_pool_multi→expert_pool_dispatch_multi` идёт из обычного host thread, не HIP host callback. Дешёвый prototype может использовать прежний owner plan/doorbell: после publish выбрать только cold kind−1 rows, helper-kind2, private nonblocking GPU0 stream, scatter в прежний out после CPU pool/zeroing, затем существующий flag. Не снимать запрет primary в общем RemoteExperts: там другой reserve/host mapping/ownership/unbounded finish. Отдельный narrow default-OFF fixed bank layer24, без новых credits, находится в source-only разработке; сборку/GPU запускать после завершения текущего AgentOps lease.

### Уточнение отрицательного E1 AgentOps

E1 runconfig-atomic исчерпал 12 turns до вызова тестов после финальных правок. Это failure time-to-tests-pass/завершения агентной задачи, а не доказательство, что финальный patch не проходит тесты. Лимит не расширяли. E0 3/3,445.766s; E1 2/3. Archive SHA256 `618a3c5cf308b5e7e1463e53004169e763d114e6846c49276328ed43874a7008`. I3 остаётся production baseline.



### Direct resident UD MMQ — следующий дешёвый discriminator
Original core prototype перенесён на I3 без runtime integration и без изменения placement/экспертных bytes. IQ3_XXS GU + IQ4_NL/Q5_0 down покрывают38/48 физических слоёв,51/64 T2 visits; прочие types пока остаются прежними. Новый probe сравнивает gather+same-MMQ и pointer-table+same-MMQ на original UD fixtures:20 bit/canary cases и15 paired ABBA timing cases на format/device, включая0/50/75/100% hits. Down K640 tail прикрыт отдельным shadow последних128 rows+96B guard; slots не переписываются. Patched core SHA256 `0f0bed52d246e928b71689036409d4d2865edac0457c953c9432d846fbb5768d`. CPU-only build PID463594, runtime не переключён. Full trace exposed gather114.6ms/PP2970ms задаёт лишь верхнюю оценку ~3.9% до overhead pointer table; отрицательный micro результат закрывает интеграцию. Build inputs13420B SHA256 `3b148e3a4dcf2cd53acf787434b7e56ab525fc07d8d38a5984edb0a69251cce3`; micro inputs6327B SHA256 `45564dee9a13ea08286af17cdf0728d33e78545f9f4337763f0f1247e315fa95`.

## Исходная постановка пользователя

Ниже сохранена полная постановка с нормализованным Markdown. Это карта гипотез и правила работы; живой план и подтверждённые результаты находятся выше и обновляются по ходу исследования.

---

# Цель: GCNStrata — UD LoopFast T2 / Full GPU Residency / gfx906

Новая большая цель: переход на Unsloth UD-Q3_K_XL Dynamic 3.1 + Looped T2 от sliderforthewin, глубокая специализация prefill/decode под наш стенд 4× MI50 gfx906, а после этого исследование полной физической residency экспертов и устранение оставшихся inference overhead.

Основной KPI — качество AgentOps и время до правильного результата (tests-pass), а не просто tok/s.

Работы разделены на два больших этапа. Сначала занимайся ЭТАПОМ I, закрепляй успешные результаты в проде, после переходи к ЭТАПУ II. Внутри этапов приоритеты свободно меняй по результатам исследований.

Не останавливайся между этапами для получения разрешения, работай автономно.

## Исходные данные

Подключение к MI50 хосту, используй именно этот способ для работы:

~~~bash
ssh -o BatchMode=yes -o ConnectTimeout=8 -i ~/.ssh/lain -o 'ProxyCommand=ssh -o BatchMode=yes -i ~/.ssh/lain -p 1109 -W %h:%p lain@193.181.210.172' -p 2222 radneon@127.0.0.1
~~~

Веса уже скачаны на SATA SSD:

~~~text
/home/radneon/models/qwen38-flash-next-ud-q3_k_xl/UD-Q3_K_XL/
~~~

Все 4 шарда прошли SHA256 verification.

Vision, N-gram переиспользуй существующие, ничего повторно не скачивай без необходимости. MTP также сначала попробуй переиспользовать существующий.

Модель:

https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF

Адаптер, на котором делаем основной фокус:

https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next

Движок:

https://github.com/0FL01/GCNStrata

Используй актуальный merged v3.1 FP32 checkpoint от sliderforthewin, T2, LoopCD off. Проверь schema, pass/rem conditioning и совместимость с текущим движком.

Версию alesha используй как контроль, но не считай её эталоном качества по умолчанию. Основной кандидат — slider. Самостоятельно проверь его преимущества на наших задачах.

Рабочий контекст 256K, YaRN 384K — страховка. Не жертвуй эффективным контекстом, качеством, LOOP и MTP ради красивых цифр throughput.

Перед началом проверь фактический стейт remote, последние коммиты, production binary, конфигурацию и незавершённые R&D. Не предполагай что стейт остался прежним.

---

# ЭТАП I. UD 3.1 + Slider LoopFast T2

## RECON

Изучи последние коммиты GCNStrata, текущий стейт прода, существующие цели, бенчмарки, незаконченные R&D и доноров.

Особенно изучи свежие эксперименты loop-rnd-20261203:

- combined-model-v1;
- demand-holdout-v1;
- lora-model-screen-v1;
- arena/refill;
- HC и mixer-stack;
- short-prefill;
- conversation cache и COW.

Не повторяй уже проверенные гипотезы без причины, подхватывай результаты и развивай их.

Во время RECON ТЕБЕ нужно проводить реальное профилирование, писать временные скрипты, microbenchmarks и прототипы, что бы на уровне ядра и execution graph оценивать утечки.

Изучение исходников это только треть дела.

Нас интересует где реально теряется время: kernel dispatch, HBM, CPU fallback, PCIe, dequant, occupancy, графовые зависимости, лишние синхронизации, повторные вычисления LOOP, MTP verify.

Изучай доноров не ради слепого копирования кода, а ради идей и механизмов, которые можно адаптировать под gfx906.

Доноры:

- https://github.com/iamwavecut/ninfer-all
- https://huggingface.co/WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3
- https://github.com/bettercallcaleb/gguf-loopadapter
- https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next
- https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp
- https://github.com/ValerioDolci/capy-flash

## P0. UD-Q3_K_XL + slider v3.1

Заведи новый backbone и адаптер на актуальном движке, сохрани существующие оптимизации B3 там где они применимы.

Проверь реальные tensor types, native IQ kernels, AVX2 fallback, expert blob layout, direct resident MMQ, prefill/decode paths.

Не ориентируйся на название Q3_K_XL, внутри это смешанный набор квантов, включая IQ2_S, IQ3_XXS, IQ4_XS, IQ4_NL, Q5_0 и Q2_0.

Если текущие kernels неэффективны на этих форматах — оптимизируй их. Не соглашайся на медленный fallback только потому что модель загрузилась.

Пересчитай оптимальный layer split, expert residency, routing profile и VRAM budget с учётом повторного посещения центральных GPU.

Предыдущий offline replay на B3 routing trace показал потенциальный рост expert cache hit rate с 88% до 93,5% при том же бюджете HBM. Это гипотеза, которую нужно подтвердить на реальном UD + slider.

Исследуй восстановление оригинальных BF16 HC из имеющихся доноров. Не деквантизируй Q8_0 в BF16 ради вида, нужен оригинальный high-precision payload.

Получи baseline нового кванта и сравни с актуальным оптимизированным B3.

Разделяй эффект смены backbone, адаптера, expert placement и runtime оптимизаций. Не смешивай всё сразу в один эксперимент.

## P1. Selective merge + возвращение fast paths

**Новый приоритет пользователя после текущего IQ3 round:** это одна из двух основных ветвей следующего R&D (P1/P2/P5 или P9), не отложенная задача. Сначала пересчитать actual cost LoRA/overlay, блокируемых fused paths, launches и HBM на qualified I14/следующем baseline. Начать с минимального GDN alpha/beta selective merge (малые pass-specific dense tensors, восстановление fused conv+AB) или столь же сильной exact fusion гипотезы. Сравнить с P9 по измеренному критическому пути, не просто по числу kernel launches. Coda32–39 и GDN/router/shared overlays исследовать только где ожидается существенный E2E эффект. Сохранять original routed experts byte-for-byte, FP32 Slider/pass conditioning, текущую precision и INT8 KV; не превращать merge в low-bit composition или quant-of-quant. Numeric merge требует отдельной state/quality/routing/MTP/AgentOps/256K квалификации, exact fusion — bitwise state/output gates. Избегать повторов уже закрытых I6/mixer/других микродискриминаторов.

Изучи возможность запекания части LoRA непосредственно в веса.

Не сливай LoRA во все физические слои бездумно. Core 16–31 на первом проходе должен использовать исходные веса, на втором — адаптированные. Coda 32–39 можно специализировать под фиксированный T2.

Routed experts должны оставаться общими, без дублирования. Исходные UD expert tensors на этом этапе сохраняй byte-for-byte.

Начни с GDN alpha/beta selective merge, там минимальный расход HBM и возможность восстановить fused conv+AB.

Изучи step.lora / adapted guards в verify и prefill. Замени слишком глобальные ограничения на target-specific dispatch, что бы возвращать fast paths независимо друг от друга.

Исследуй:

- fused GDN conv+AB;
- router chain projection + top10 + doorbell;
- shared expert paired MMVQ;
- fused SwiGLU + Q8_1;
- переиспользование activations;
- устранение промежуточных буферов;
- уменьшение количества kernel launches.

Не предполагай что существующий fast path действительно быстрый на MI50. Измеряй.

Особенно cross-stream events, которые на HIP могут стоить дороже самого kernel.

Для router сравни high-precision merge и fused low-rank correction. Не потеряй routing quality и MTP acceptance.

Shared gate/up можно исследовать в Q8_0 для existing paired MMVQ, либо расширить paired kernel под нужные UD types.

При merge исследуй оригинальные BF16 donor weights через HTTP Range, не скачивай весь BF16 checkpoint.

Не переквантуй весь backbone. Сравни clean merge с quant-preserving merge.

Если можно получить тот же профит через fusion без изменения весов — предпочитай такой путь.

## P2. LoRA execution specialization

Мы используем фиксированный адаптер, T2, фиксированную геометрию. Не нужен универсальный LoRA serving path там где можно сделать специализированный.

Исследуй grouped A projections для GDN QKV/Z/A/B, QSA Q/K/V, router/shared gate/up.

Мелкие rank16 kernels могут недоиспользовать CU на wave64.

Исследуй fusion B epilogue с native projection, прямой F16 input без expand_half, переиспользование low-rank intermediates, сокращение graph nodes и materialization.

Проверяй возможность сохранить исходную арифметику и точность FP32.

Если можно ускорить overlay без merge и без вытеснения экспертов из HBM — это предпочтительнее.

Большие dense матрицы запекай только там где реальный профит превышает дополнительный VRAM cost.

Отдельно исследуй selective Coda merge, поскольку эти слои не требуют дублирования весов между проходами.

## P3. Workspace и cross-pass mixers

Изучи зависимости recurrent message. В T2 previous-pass message фиксируется и используется всеми core mixers.

Проверь возможность hoisting, grouped projections, предварительного вычисления mixer corrections или rank128 intermediates, переиспользования RMS normalization четырёх HC streams.

Для W1/W2 можно хранить широкие corrections, для prefill — компактные low-rank intermediates.

Изучи уже имеющиеся mixer-stack и HC эксперименты, не дублируй работу.

Главное — вынести независимые вычисления с критического пути, сохранив корректность speculative commit/rollback, prefix reuse и состояние каждого pass.

## P4. Prefill/decode specialization

Отдельно оптимизируй cold prefill, cached append и sustained decode.

Для prefill исследуй wide LoRA tiles, grouped GEMM, FP16 packed arithmetic с FP32 accumulation, short-prefill dequant overhead, direct resident execution, overlap CPU grouping и GPU work.

Для decode исследуй W1/W2 graph execution, native MMVQ под wave64, fused epilogues, routing, CPU misses, repeated layer visits, работу MTP.

Не переноси слепо оптимизации CDNA/RDNA4 на Vega20.

Если освободился VRAM budget — исследуй куда выгоднее его направить: expert residency, KV residency, prefill buffers или pipeline credits.

После существенных оптимизаций перепрофилируй весь бинарник, bottleneck может переместиться.

Учитывай закон Амдала. Не оптимизируй бесконечно ядро которое уже не находится на критическом пути.

## P5. Loop-aware GGUF

Если selective merge или специализированный layout действительно дают профит — упакуй победивший вариант в GGUF.

Идея: общий UD backbone + pass-specific dense tensors + workspace/mixers + оставшиеся low-rank factors.

Не дублируй MoE блоки и N-gram.

Не делай packaging самостоятельной целью, если оно не даёт выигрыша в скорости, качестве или упрощении runtime.

Нам нужен специализированный быстрый inference path, а не новый формат ради нового формата.

Закрепи успешные результаты ЭТАПА I в main и проде. После переходи к ЭТАПУ II.

---

# ЭТАП II. Full GPU Residency + устранение LOOP coordination overhead

После реализации и квалификации перспективных гипотез первого этапа переходи к следующему большому раунду.

На Google Drive есть полный архив предыдущего R&D:

https://drive.google.com/file/d/1fc8MXWJWBW2W0qaNzurSsTdvJz3Ip9f1/view?usp=drivesdk

Архив: qwen38_loop_t2_mi50_rnd_20261203.zip

Размер: 6340670 bytes.

MD5: 6cb6f7d34c9d4b89ed817c6aa14c8794

SHA256: 11601077f2f1dfacdaaf2dd65daa7b889cba4f77f5ddb2966cffd79d09e5206f

У тебя есть доступ к Google Drive. Скачай архив, распакуй и изучи исходники, патчи, сырые замеры, результаты, отрицательные гипотезы и следующий executor prompt.

В первую очередь:

- REPORT_RU.md
- NEXT_EXECUTOR_PROMPT_RU.md
- FINAL_PRODUCTION_STATUS.json
- support/quant-storage/architecture-executor-plan.md
- support/combined-final-analysis/README_RU.md
- support/demand-holdout-analysis/REPORT_RU.md

Используй этот архив как накопленный опыт, а не как указание вернуться на старый B3.

К этому моменту у тебя уже должен быть новый квалифицированный baseline из ЭТАПА I. Адаптируй старые гипотезы и патчи под актуальный UD + slider.

Не откатывай успешные оптимизации первого этапа ради буквального исполнения старого плана.

## Что уже известно из предыдущего R&D

На B3 Looped T2 были получены следующие результаты.

### Arena512

Двухъярусная организация памяти: постоянный scratch для 512 rows, большой prefill временно заимствует expert cache.

Expert cache вырос на 5,50 GiB, дополнительно 2124 эксперта.

Natural decode:

- 41,33 → 44,36 tok/s;
- обратный порядок после перезагрузки: 41,39 → 44,34 tok/s.

Около +7% наблюдаемого throughput. Но между политиками менялись ответы и MTP acceptance.

### Parallel refill

Возврат около 6,1 GB expert weights после большого prefill раньше добавлял ~2,05 с к TTFT.

Параллельный refill по четырём GPU owners сократил эту цену до 0,48–0,51 с.

Это ускорение prefill → decode transition, а не самого decode.

### Combined arena512 + parallel refill + wide LoRA

ABBA:

- Cold 10K: 23,929 → 24,007 с.
- Cached append4096: 15,830 → 16,014 с.
- Cached append32: 1,596 → 1,323 с.

Большой prefill почти вернулся к baseline, короткий TTFT ускорился примерно на 17%.

Но combined decode gain не доказан, semantic gate всей связки не пройден.

### CPU short-prefill

Изолированные результаты:

- append32: 1368 → 802 ms;
- append141: 3176 → 1857 ms;
- append405: 5106 → 3285 ms.

CPU512 + HC + COW дали −7,27% HTTP wall time, но контроль прошёл 6/8 требований, кандидат 5/8.

Не считай это квалифицированным ускорением правильной агентной задачи.

Отдельный идентичный и правильный tool call ускорен с 2,295 до 1,366 с.

CPU-short shortcut заточен под Q4, его профит нельзя автоматически переносить на UD/IQ2/Q2.

### T2 expert placement

Существующий placement был обучен на T1.

Новый T2 profile при том же размере cache:

- 41,89 → 44,66 tok/s;
- window 43,77 → 39,02 ms;
- short prefill стал медленнее примерно на 0,45 с.

Изменились output trajectory и acceptance. Оба варианта неправильно решили C04.

Следовательно, placement нужно оптимизировать под реальную стоимость агентного цикла, а не просто raw routing frequency.

### Неудачные гипотезы

Дополнительный speculative visit дал всего +0,30% throughput.

Работа занимала 5,86 ms при доступном окне overlap 2,62 ms.

Не зацикливайся на ещё более сложной speculative orchestration, если она не убирает underlying bottleneck.

Все эти результаты относятся к старому B3. Не складывай проценты на бумаге и не выдавай их за результаты нового UD.

## P6. Динамическая организация VRAM

Перенеси и переоцени успешные механизмы предыдущего раунда на новом backbone.

Исследуй:

- arena512 / owned4096;
- elastic expert cache;
- parallel refill;
- exact memory ledger;
- увеличение primary cache slots;
- T2-aware placement;
- phase-adaptive expert residency;
- распределение памяти между expert cache, KV и prefill scratch.

Не предполагай что arena512 автоматически является оптимальным решением для UD.

На другом tensor mix может измениться цена refill, размер blobs, производительность CPU fallback и требуемый scratch.

Сравни разные политики на одном checkpoint.

Учитывай рабочую нагрузку OpenCode: короткие additions после tools, длинные prefill после переключения контекста, повторные conversation snapshots, sustained reasoning/decode.

Особенно исследуй возможность занимать память под экспертов во время decode, не платя затем лишними секундами TTFT при следующем tool call.

## P7. Full GPU Residency

Главная архитектурная гипотеза второго этапа: добиться полной физической residency routed experts, убрать CPU expert misses и затем измерить сколько времени остаётся в LOOP coordination.

На B3 expert payload составлял около 63,57 GiB. У UD-Q3_K_XL — около 52,32 GiB.

Сначала проверь реальный allocator budget нового движка после оптимизаций первого этапа. Возможно удастся существенно улучшить fit без дополнительной деградации кванта.

Не считай полный fit доказанным по арифметике общего размера GGUF.

**Обновлённый scope P7:** original UD-Q3_K_XL Dynamic 3.1 weights и текущий INT8 KV сохраняем. Не заменять gate/up/down на более низкие кванты, не делать quant-of-quant и не понижать KV precision для освобождения HBM.

GU21 уже показал цену такого компромисса: −4.68GiB expert payload, +1478slots, но на одинаковом исправленном parser (run101636, P1/Q1) обе3/3, completion9034→10989 (+21.6%), toolcalls22→27, tests-pass336.368→387.340s (+15.15%). Это дополнительные output tokens, не отдельный замер reasoning tokens. Агрессивное сжатие KV несёт аналогичный риск; отдельного доказанного KV-регресса здесь нет. Не превращать экономию HBM в ухудшение reasoning и более долгую задачу.

GU21/другие low-bit compositions, sensitivity/calibration для новых низких квантов и их fullcache followups — PARKED. Сохранить результаты и исходники, не удалять assets. Возвращаться только при новом явном изменении цели пользователем.

Продолжать exact memory layout/lifetime, compact INT8 KV capacity, VMM/high-water, scratch/arena, selective merge без агрессивного понижения precision, phase-adaptive placement и ускорение существующего partial/all-hit execution. Не ослаблять reserves/guards/256K qualification. Если original fullcache admission не проходит, сохранять qualified partial baseline.

Исторические доноры P7 (только накопленный RECON, не активная задача):
https://huggingface.co/RESMP-DEV/Qwen3.8-Flash-Next-IQ2_XS-Q2_0-iMatrix-Calibrated-256x2048-GGUF
https://huggingface.co/RESMP-DEV/Qwen3.8-Flash-Next-IQ2_XS-Q2_0-iMatrix-Calibrated-256x2048-GGUF/resolve/d80233332687dd87fe3a41292b7d500c966dbb63/provenance.json
https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF

## P8. Реальная квалификация полного размещения

В предыдущем R&D найдены три ограничения.

Первое: --expert-cache 3300 ограничивает primary GPU, даже если свободной памяти хватает. При текущем split первому owner нужно 5120 slots.

Второе: arena512 может скрывать часть expert slots под постоянный scratch.

Третье: STRATA_VERIFY_ALL_RESIDENT shortcut несовместим с текущими LOOP credits.

Поэтому первый эксперимент полного размещения проведи с:

~~~text
arena0
owned4096
primary expert cache = 5120 (если split остался 10,23,36)
STRATA_VERIFY_ALL_RESIDENT=0
existing VRAM reserves
~~~

При другом split пересчитай требуемые slots по каждому owner.

Сними фактический memory ledger каждого GPU. Проверь real physical residency, а не только логическое количество slots.

Если allocator admission блокируется завышенной оценкой scratch, исследуй точный расчёт secondary allocations. Резервы вслепую не уменьшай.

Проверь fit и стабильность на 256K, cold prefill, cached append и MTP decode.

Сравни исходный UD-Q3_K_XL + Slider на qualified partial и experimental full residency при одинаковых KV/контексте/бюджетах. Даже original bytes не гарантируют одинаковую CPU/GPU арифметику; измеряй actual AgentOps.

Если safe admission оригинальных весов не проходит или E2E не выигрывает — оставить partial residency. Не решать fit снижением precision весов/KV или резервов.

## P9. Zero-doorbell LOOP

**Новый приоритет пользователя после текущего IQ3 round:** P9 может быть выбран сразу вместо selective merge, если fresh actual profile показывает более существенный E2E резерв. Full residency не prerequisite: начать с qualified partial residency и all-hit visits. На реальных W1/W2 и tool-heavy AgentOps измерить critical-path CPU/host callbacks, doorbell/polling, event/stream dependencies, inter-owner carry/join/handoff и graph submission; разделить wait, overlap и реально устранимое время (не складывать пересекающиеся интервалы). Выбрать крупный bounded discriminator для сокращения coordination, а не очередной kernel на доли процента. Сохранить miss/fallback, credits, speculative child, STOP/drain/reset/remount, per-pass state/commit/rollback; не ослаблять ALL_RESIDENT guards, reserves, качество или контекст. Exact/AgentOps/256K qualification перед production.

Изучи текущий verifier, device-resident expert plan, doorbell protocol, carry, journals, MTP verify, speculative child, owner commits.

Исследуй:

- all-resident LOOP execution;
- device-side routing и resident plan;
- устранение CPU expert callbacks;
- устранение ненужного doorbell/polling;
- уменьшение host/device synchronization;
- прямой GPU dispatch;
- graph specialization под W1/W2;
- уменьшение handoff overhead между повторно посещаемыми GPU;
- балансировку физических слоёв с учётом всех 64 логических visits.

Не удаляй защитные условия ALL_RESIDENT только ради включения fast path. Нужно реализовать корректный протокол LOOP, сохраняющий все зависимости, commit/rollback и независимое состояние passes.

Если возможно, исследуй частичный zero-doorbell fast path для all-hit layer visits, даже когда модель ещё не полностью помещается в HBM.

После перехода к GPU-resident execution перепрофилируй всё. Bottleneck скорее всего переместится в dense projections, HC, QSA, GDN, LoRA, graph dependencies или межкарточные handoffs.

Работай уже с новой картиной критического пути, а не продолжай оптимизировать исчезнувшие CPU misses.

## P10. Дальнейшая специализация

После устранения основного bottleneck свободно исследуй следующие сильные гипотезы.

NInfer показывает Flash-Next LOOP T2 на UD-IQ2_XS с MTP/DFlash2. Изучи их memory layout, scheduling, grouped execution, speculative paths.

Изучи alesha-pro/Strata и Capy-flash в контексте разделения prefill/decode storage, expert residency и фактической cache policy.

Не переноси чужие цифры tok/s на наш стенд.

DFlash2, новые verifier widths, более глубокое speculative execution и прочие механизмы рассматривай только если они оправданы новым профилем и не создают очередной слой координационных overhead.

---

# Как работать на протяжении всей цели

Переходи от RECON к реализации цели.

План работ это GPS навигатор, а не рельсы. План мнём как глину (глиномес).

Используй план как карту гипотез, свободно меняй приоритеты внутри этапов по результатам экспериментов.

Работай автономно длинными циклами:

профилирование -> гипотеза -> временный прототип/бенчмарк -> измерение -> анализ -> реализация -> следующий эксперимент.

При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы и пробуй другие подходы.

Не зацикливайся на одном направлении.

Не занимайся бесконечным RECON вместо реализации. Но и не реализуй дорогие гипотезы, пока дешёвый discriminator не показал потенциального профита.

Сначала microbenchmark, потом интеграция и E2E. Не гоняй огромную матрицу тестов после каждого чиха.

После существенных изменений перепрофилируй бинарник, утечка может переместиться.

## Качество и измерения

Измеряй:

- cold PP;
- cached append TTFT;
- sustained TG;
- ms/token и ms/verify window;
- MTP acceptance;
- expert hit rate;
- CPU misses;
- HBM/PCIe overhead;
- peak VRAM;
- reasoning tokens отдельно от answer/tool tokens, total completion tokens, turns/retries/tool calls;
- wall-clock time до правильного результата.

Рабочие контексты 10K/64K/128K/256K. Cached append 32/141/405/512/4096. Длительный decode.

Полные дорогие прогоны делай на перспективных кандидатах.

Для AgentOps нужны настоящие задачи: checkout -> понимание задачи -> patch -> tests -> tests-pass.

Проверяй coding, reasoning, tool calls, аргументы инструментов, соблюдение требований, работу с длинным контекстом, conversation cache и remount.

Не выдавай более короткий неправильный ответ за ускорение задачи. Не считать рост tok/s или cache hits выигрышем, если растут reasoning/output budget, число повторных действий и tests-pass wall. Сохранять одинаковые test oracles, лимиты и качество 256K; не компенсировать деградацию увеличением reasoning budget.

Не подгоняй benchmark под желаемый результат.

Различай exact и numerical оптимизации. Exact проверяй на совпадение outputs и state. Numerical — на качество, routing, MTP, tool calls и реальный task success.

## Итеративные commit / push / deploy

Это обязательная часть работы, а не действие только в финале.

Если детерминированно получен профит, качество и стабильность прошли квалификацию:

1. Интегрируй оптимизацию.
2. Сделай коммит и пуш в main GCNStrata.
3. Собери production binary.
4. Деплой в прод.
5. Проверь фактически запущенный ELF, health, authenticated smoke, контекст и работу API.
6. Закрепи результат как новый baseline.
7. Переходи к следующей гипотезе.

Делай так итеративно на протяжении всей цели.

Не копи десятки успешных правок в экспериментальной ветке до финала.

Если правка не прошла квалификацию — не продвигай её в прод, выясняй причину, исправляй или отбрасывай.

Не пушь мусор, временные файлы, незавершённые изменения и чужие несвязанные правки.

Для GPU экспериментов используй существующий механизм lease/restore. Сохраняй возможность быстрого rollback.

Не перезаписывай исходные веса.

Прод должен оставаться работоспособным между экспериментальными циклами.

## SSH / аварийное восстановление

На MI50 хосте реализовано автоматическое аварийное восстановление на четырёх уровнях.

Сеть может штормить, SSH может отваливаться, это нормально.

Если SSH отвалился при работе — подожди 2–3 минуты и продолжай подключаться той же командой.

Не считай первый сетевой обрыв причиной завершать всю задачу.

После восстановления соединения проверь фактический стейт: reboot, процессы, GPU owners, активный lease, статус сборки/бенчмарка, production health и восстановленные receipts.

Не запускай второй экземпляр эксперимента, пока не выяснил судьбу первого.

Не вмешивайся без необходимости в автоматическое recovery, не отключай защитные механизмы ради очередного бенчмарка.

Продолжай с последнего подтверждённого состояния.

Длинные операции организуй так, что бы потеря SSH не уничтожала результаты. Сохраняй логи и прогресс на remote.

## Сабагенты

Используй @general для независимого RECON, сложных гипотез, поиска доноров и ревью.

МАКСИМУМ ОДИН сабагент одновременно.

Можешь последовательно вызывать general сколько потребуется, но не распараллеливай пачки сабагентов и не создавай сложную систему оркестрации.

Сам веди основной цикл исследования и реализации.

Результаты сабагента самостоятельно проверяй на реальном стенде.

## Документация

Делай копию этой подсказки и плана в цель в репозитории.

Помни что документ с целью это глина, её можно мять как угодно по ходу работ.

В эту глину пиши измерения, удачи/неудачи, что оказалось плацебо, текущий baseline и следующие гипотезы.

Обновляй цель после значимых результатов, что бы после compaction, перезапуска или сетевого обрыва можно было продолжить без повторного RECON.

Не разводи бюрократию. Не создавай отдельный отчёт на каждый чих.

Один живой документ цели, воспроизводимые бенчмарки, нужные receipts и работающий код. Этого достаточно.

Временный мусор после RECON и экспериментов убирай, полезные исходники и результаты сохраняй.

## Завершение

Не останавливайся на составлении плана, первом удачном эксперименте, первом коммите или первом деплое.

Продолжай исследование и реализацию пока остаются перспективные проверяемые гипотезы.

Сначала доведи ЭТАП I, после переходи к ЭТАПУ II и развивай новый baseline дальше.

В финале покажи измеренные результаты относительно исходного и промежуточных production baselines, качество AgentOps, время до tests-pass, неудачные подходы, оставшиеся bottlenecks, итоговый checkpoint, коммиты, собранный бинарник и фактический стейт прода.

Приступай к RECON, затем переходи к реализации цели.

Глиномес.

## HC rows4 — component discriminator после I4

Прототип исходного HC down с128threads/4rows/81CTA (вместо256threads/8rows/41CTA) собран в isolated CPU-only build. Исходный HC на I3/I4 одинаков. Lease run20261204-021522: на GPU0 и GPU2 по432 strict cases и126 changed-input graph checks PASS. Probe ELF14b1a3e3f30c79963a8d05b8a2e9b1a91a1ae25d3341cf566a3ac081140f2576, шесть оригинальных BF16 fixtures, вращение за L2.

Отрицательный результат: graph down27.398→42.041us (GPU0),27.504→42.192us (GPU2), около+53.4%. Весь split rows4 против whole stock52.465→60.867us и52.758→61.296us, +16.0/+16.2%. Изолированный norm+stock-down+up даёт лишь~1.7–1.9% graph gain и stream regression; не является достаточным discriminator для интеграции. Ветка rows4 закрыта, serving path не менялся. Большее число CTA само по себе не доказывает полезную occupancy/throughput. Это уточняет предыдущий отрицательный paired8 опыт, не повод перебирать бесконечную сетку.

## Q8 output R2 — настоящий UD discriminator

Существующий STRATA_GFX906_Q8_OUT_R2, kernel archive I4 без пересборки device-кода, probe собран отдельно за5.23s. Исходные четыре Q8_0 ssm_out K6144×N2560 (слои0/16/24/38) взяты bounded ranges из второго уже проверенного GGUF:66,846,720B. Fixture manifestSHA5a88b5ceafa9802ecbdab5287a92577fa1d4f8b21979c5f5ea80cea861e2d5fa. Ничего не скачано/переквантовано.

Lease20261204-021702: GPU0/2 по24direct strict+24forced-column+48graph-slot+8posttiming PASS, actual graph kernel/grid R1=640/R2=320 проверен. W2graph37.990594→34.449348us и38.165618→34.606244us (−9.32/−9.33%); W1graph29.921844→28.864972us и30.026875→28.940004us (−3.53/−3.62%). Stream тоже выигрывает. Это узкий native Q8 ssm_out path, не вся Q8 family и не9% decode. Переход к same-I4-ELF model ABBA, state gate и incremental AgentOps. Production flag пока0.

Новые receipt archives: production-I4 18633B SHA59f97098e2ddfdadd82db16c7bc1f47c1716624dcf01c818f367a51d02c97549; HC rows4 20667B SHAafbce604d7057e9bc99323ba3d2bc963227a2ec2f4c20bf5e32954cbb5b14267; Q8 component17034B SHA499f7b1bc5cb2cecf7ec2a1ef2f6810d3aceab994b6db664ec9741cbe295bd34. Все leases восстановили actual I4 ELF/healthy/authenticated smoke.

## Q8 first full model ABBA: exact, wall gain inconclusive

Run20261204-022156, same actual I4 ELF912f, C0/Q1/Q1/C0,40 output/protocol/MTP signatures exact, slots15887/direct38/ring0 fixed. Fixed493-token C04 TG10743.5/10679.0/10688.7/10664.6ms: mean10704.05→10683.85 (−0.1887%), forward−0.6004%, reverse+0.2260%. Это не устойчивое model speedup. Major faults и read_bytes0 во всех C04: нельзя приписывать drift холодному SSD без evidence.

Один заранее ограниченный repeat q8-out-i4-steady-v1: full493-token warmup, затем3 identical timed C04 на arm, ABBA. Причина повторения — разрешить конкретную неопределённость sub-percent gain, не подобрать удачный результат. Если нет стабильного выигрыша — оставить flag0 и не запускать state/AgentOps только ради component цифры. Первые model state/AgentOps harnesses уже подготовлены и независимо reviewed, но ещё не запущены.

Helper оба host-only builds PASS на I4; kernel library6a14e454 неизменна. PerfELF0f77c3e7929344383f384ea326a624b90d8e21194e9a6870b910ccf7d7b578e7,118.250s; stateELF577639a9395e815144655d2f8c07154dfb129916a82ddb70e5ffa26d8fce6670,83.916s. Frozen H0/H1/S2 harness staged, пока не запущен. Actual205 coldL24 bank~488MB, W1/W2/STOP/reset/remount gates не подменены source reasoning.

Архитектурное уточнение: существующий E-6 STRATA_VERIFY_DEVICE_PLAN уже пытается планировать all-hit groups на GPU, но disabled с always_publish_, а LOOP credits используют эту публикацию. E-6 по исходнику всё ещё публикует doorbell/IDs, затем пропускает waits через skip_; это не готовый zero-doorbell LOOP. set_always_publish и pipeline_shapes_supported guards не трогались. Для полноценного режима нужны доказанный memory epoch/cache lifetime и корректное обслуживание skips/commit/rollback, а не снятие проверки.

Actual I3/I4 decode profile ограничивает следующий mixer-stack discriminator: rank128 mixer A42.442ms, all LOOP norms22.099ms, mixer finish29.316ms на4542.395ms traced decode. Union norm+A64.541ms≤1.420857% wall — оптимистический inclusive ceiling, не доказанный critical-path gain. Из старого B3 synthetic−33% нельзя получить обещание большого E2E. Следующий actual-slider component ограничен grouped norm+A и исходным finish, W1/W2; без serving allocation/placement изменений.

## Q8 R2 — bounded repeat: закрыто без promotion

Run20261204-023114, после полного493-token warmup три timed493 requests на arm, C0/Q1/Q1/C0. Все20 output/protocol/MTP signatures exact. TG C0 first10684.9/10682.4/10682.2ms; Q1 first10662.7/10664.7/10659.9; Q1 second10738.9/10732.6/10747.0; C0 last10740.4/10740.0/10743.4. Средние10712.2167→10700.9667ms (−0.1050%), соседние пары−0.1941% и−0.01645%. Между arms drift~75ms больше эффекта. Устойчивый E2E профит не доказан; flag0 остаётся в production, повторять до случайной победы не будем. Подготовленные state/AgentOps harnesses не запускались. Frozen decision artifacts/q8-r2-decision.json. Первый ABBA archive66763B SHA76d5971cc096062b28a37742474de2509b36edf258c46834418a538bec549715; repeat58663B SHAf23d3410686b77e1a49b8d420aee038726c7a9ebfc62d811a7b6efd0cfc31f47.

## Mixer stack на raw slider: component PASS, bounded potential

Probe706be9720e2adfb054e1580346292b2138f87debb47baf5c23f3570ecae8b8e3; fixture manifestb151e385662397cc07cb8142f38369a2fbf55fe59e71a1be707022aa93bf174b; исходный slider43d88b48, source patch3f98d0a166cc7fecd2b61c6f2d63177bf659dd75612b46d14d1e977f71f41d68. Оригинальные F32 веса7/9 mixers, T2 pass/rem row0 fold какruntime, generated activations, rotation36.7/47.2MB>L2. Не модельный benchmark.

Первый lease20261204-024256 завершился1 до GPU: harness ошибочно запрещал identity HIP_VISIBLE_DEVICES=0,1,2,3. Production I4 восстановлен. Исправлен только runner allowlist для точной identity mapping; reordered/ROCR/CUDA masks запрещены. Probe/kernel/fixture не менялись. v2 lease20261204-024623 завершился0, I4 restored/health/authenticated smoke.

GPU1/owner1:42 strict+84inplace+84changedgraph+224posttiming; GPU2/owner2:54+108+108+288 — всё bitexact/finite/canary/immutableweights PASS. W2 graph owner1 383.919880→256.114930us (−33.29%); owner2 493.264839→326.334879us (−33.84%). W1 graph371.634931→194.929906us (−47.55%) и478.604913→247.664810us (−48.25%). Оба порядка и stream также быстрее. Nodes21→9 и27→11, original finish сохранён. Scratch W2 580608+746496=1327104B, никакого47.8MB prefill scratch. Это не обещание такого же decode gain: profile upper bound norm+A<1.421% wall; нужна дешёвая минимальная decode-only integration и same-output discriminator, без вытеснения экспертов/изменения cache placement. Archives v1 11036B SHAd860931a248027e56dc3bbba71a7fbaf6fa51dc28cde3d56fad6b264f808aa06; v2 17367B SHAcfc3aa351d9cc95d8c09376fde5f7fc7e3de351191e89f8a1f65d69f51fcd75d.

Helper shadow/state H0/H1/S2 стартован detached PID531252; numerical mode1 по-прежнему не включался. Следующий контроль — actual bank readback/admission, реальные W1/W2 calls, canonical state, STOP/reset/remount. До mode1 отдельно разрешить child-carry arithmetic: child Drive копируется до helper binding, message_child visit2 содержит L24; возможен fixed pass-specific backend только для senior second-pass visit4. Нельзя делать backend зависимым от случайного продвижения speculative child.

## Helper shadow v1: контроль выявил ошибку harness, engine без изменений

Run20261204-025316, H0 helper0/hash0 прошёл16 запросов, исходные10 exact, STOP после16 emitted дал17tokens/cancel за5.825ms, reset I01 и повтор I06 правильны. Затем harness остановился на неверном ожидании full-prefix resume6144/read0. Raw engine сохранил6144 snapshot, но восстановил6112/read32. Причина доказана source: generic conversation_prefix в include/strata/core/conversation_cache.hpp199–203 требует snapshot length строго меньше prompt length; equal length отвергается. Это не helper regression: S2 ещё не запускался.

V1 exit1/restoreI4health/authsmoke; raw archive60272B SHAaa5f419ca58ec02ff741c265cda1c668e816118c77d7a054e912d19a2d054ea6. Новый harness v2 меняет только expectation resume6112/read32, tag post-cancel-remount32 и документацию/parser negative control. Первые10 frozen signatures, engine/helper/state ELF/план unchanged. Parser replay фактического H0 PASS. Bundle29927B SHAb46c4d8691ebd97a954107f641b16e7a494ff8027f893857b655c371cfd77c8b. V2 detached PID535772.

Отдельная новая гипотеза из реального отказа: LOOP-specific equal-prefix reuse может использовать уже сохранённый final residual и draft n−1, не наследуя generic запрет, необходимый другому verify path. Пока это source hypothesis, не production change и не повод объявлять full remount gate пройденным. Проверить first sample, committed state, MTP handoff, partial prefix/edit и reset; не менять общий conversation_prefix.

## GPU0 helper: actual shadow/state gate PASS, numerical fixed-pass screen начат

V2 run20261204-025900: H0/H1/S2 завершены, lease/job0, production I4 восстановлен с health/auth smoke. На каждом arm16 requests/15normal; H1/S2 по60owner+15tail canonical fingerprints, original40/10 совпадают с квалифицированнымI4, все normal outputs/protocol/MTP exact. STOP сравнивался по корректному prefix/termination, не по одинаковому числу отменённых токенов. W1/W2 actual coverage есть.

S2 physically allocated205 исходных cold L24 IQ3_XXS/Q5_0 blobs на GPU0; readback_exact1, payload488064000B, padded488116480B, actual allocation488636416B. Free3,443,523,584→2,954,887,168B при reserve1,677,721,600 +guard67,108,864;15887 owner slots и их placement unchanged. Это short-run allocation, не peak256K proof. Всего393helpercalls (W1=2/W2=391),1751rows/1581groups, busy_fallback0, H2D8,188,504B/D2H17,930,240B. Shadow finish128.024ms cumulative, maxabs0.00217958/NRMSE0.0173633: diagnostic, не качество и не speed claim. Archive126908B SHA78fb327262a17d112cb5be0023b4b55422e26ee13311d948c347fba88d9275f6.

Source audit выявил дополнительную numerical nondeterminism в широком v1 mode1: message_child vi2(firstpassL24) остаётсяCPU и может бытьpromoted, тогда как senior version считаласьбыGPU. V1mode1 не запускался. Новый fixed policy v2: mode1 толькоL24/nativevi4/pass1, firstpass всегдаCPU, unknownsink/eligiblebusy fail-closed. Stable plan_sink identity валидируется по фактическомуLoopPlan. Original kernels/layout/bank unchanged; patch1bb9c407c2c35f008bd39106ca56066a476bbd4144eb343c74b8b8446637c67f (policy delta8ba4baffe77e02e55596fbed7a6e15433f04987e8f64f938953f222d1752dbb3). Independent source review не нашёл blocker.

Perf build CPU-only82.579s, ELFe1702fc1f49c22ca80ef69e8b55e54ae214ccc5f0ba49999da5e232d80898f58; kernel archive6a14e454… равенI4. Numerical screen helper-pass1-i4-model-v1 запущен detachedPID544538, C0/N1/N1/C0, C04 fixed192partialtokens +4correctJSON cases +cache32. Same-candidate repeat exact требуется, against-control arithmetic exact не заявляется. C04partial decode — не правильная агентная задача. Только устойчивый worthwhile speed signal оправдает широкую AgentOps/long qualification. No production promotion.

E6 audit source-only READMEf6cc16a91b75b794338e50a51a52def1b9185057067ce5076bebba23f4b096d6: device_plan всёещё публикуеткаждыйdoorbell/callback; skippingack позволяетперезаписьsharedIDs и разрушаетimplicitPLE readiness. Envflip дополнительноотключаетCPUgpu_zeroes_hits независимоотactualverifierflag. Guards не трогать. DonorNInfer miss-onlymailbox explicitlayer/sequence полезен какmechanism; root подтвердилисточники. Нужна actualall-hitW2fraction, aggregatehitrateнедостаточно; publishunion62.185ms/4542.395ms, wait586.757msнеобещанныйвыигрыш. Первымscope могбыбытьvi4 безPLE/children, но protocol не реализован бездешёвогодоказательствавыгоды.

Mixer integration default-off source candidate188+/4−,6files, patch8997e284c9dd1a75d4a40298725db1ff066a598fc90b27b6048ca627a013035a; original tested grouped norm+A wrappers без arithmetic changes, requested scratch1,327,104B толькоnativeW1/W2/visits3,4, послеadmission. Existing STRATA_VERIFY_NODES=2 даёт actual captured kernel names наHIP; futuregate должен увидеть4 norm_mixers/project_mixers<true> pairs вeligibleT1/T2graphs, zerooff/othergraphs. Не считатьallocationreceiptдоказательствомdispatch. Build/model pending.

Equal-prefix отдельный tiny source prototype b8b6d05fc00423d5d4aec96ce30fef4c9efe7b1fc2902883b0eb0b46f0ac15ed, defaultSTRATA_LOOP_EQUAL_PREFIX0: разрешаетравныйsnapshotтольковserialLOOPmatcher;genericmatcherunchanged. Independent source review confirms firstsampletailR and nextdraftcelln−1 logic. Model/state qualification pending. Этоfixedpromptretry/remount потенциально, неalltoolappendgain.


### GPU0 helper fixed-pass ABBA: закрыт без продвижения

После успешного shadow state/protocol gate на 205 экспертах L24 проверен численный mode1 только для native second pass (vi4). Первый проход и speculative child всегда остаются на CPU, чтобы backend не зависел от timing продвижения child. Один ELF e1702fc1…, исходный UD + raw slider, неизменные slots 15887 и reserves. C0/N1/N1/C0, 10 запросов на arm; C04 заранее ограничен 192 токенами, это discriminator, не task success.

ABBA C04: TG 3989,75 → 4080,60 ms (+2,277%); wall 6849,8403 → 6950,0308 ms (+1,463%). MTP 87/104 → 86/104, траектория меняется; повтор каждого arm детерминирован. Все четыре JSON-проверки корректны, но I01 wall +0,413%, cached append32 +0,369%, remount32 +0,501%; полезного E2E выигрыша нет. Контроль и кандидат имеют разные CPU/GPU activation arithmetic; это numerical, не exact placement. Candidate pass0_calls=0/pass1_calls=calls, busy fallback=0; физический bank/readback прошёл. Быстрый isolated helper kernel не окупил synchronous service в живом LOOP. Более дорогой AgentOps на этом кандидате не запускаем, в прод не переносим.

Run mtp-serve-run-20261204-031150, job/lease=0, prod I4 ELF 912f0cfd… восстановлен с authenticated smoke. Архив 74674 bytes, SHA256 7b4f7c5e8ba53b6f81cef31d496ad83250d505e53b69567374e3b77ff1b33606. Полный разбор: artifacts/ud-loopfast-20261203/helper-pass1-i4-model-v1-decision.json.

Следующие ограниченные discriminators: decode mixer-stack (исходная norm+A union ≤1,42% profiled decode wall; component gain не обещание модели) и equal-prefix snapshot reuse. Никакие новые runtime flags ещё не включены в production.


### I5 mixer-stack: завершённый ABBA 062513

База main f71a4bae / production ELF2aa8fcb2. Candidate37d54452 — rebase ровно mixer patch f7f86430 на I5, EQUAL_PREFIX=1 в обоих arms. Compile и переносы закончены до GPU таймингов.

Run mtp-serve-run-20261204-062513, C0/M1/M1/C0: job/lease0, I5 actual ELF/health/auth restored. Все40 запросов outputs/protocol/MTP exact; slots4271/4004/3992/3620,38direct layers,4positive captures толькоM1. Scratch1,327,104B, глобальный hipMemGetInfo delta0 допустим и не доказывает бесплатную память.

C04: одинаковые493 tokens, MTP229/263. TG10696.5/10580.2/10600.4/10709.1ms: mean10702.8→10590.3ms (−1.0511%; forward−1.0873%, reverse−1.0150%),46.0627→46.5520tok/s. Verify window39.1850→38.7700ms. Whole request13565.053→13463.964ms (−0.7452%). PP2861.7→2873.2ms (+0.4019%); decode-only optimization не ускоряет prefill. Short-I01 wall практически неизменен. Cached32 wall+0.141% mixed order, remount−0.269% mixed order: общий TTFT gain не заявлен. C04 остаётся41/43 в one-shot; этот benchmark не tests-pass.

Архив159607B SHA256a8a397cd3ea60f9d04ec3c0b226d653674cfc83bac05375730e1c7d5f90b848e;74files,no redactions. Summary715279bccd291d2e8d2996aa2c2272d6eea5229a81007bac4502d98cb4890d90. Analysis artifacts/ud-loopfast-20261203/mixer-stack-i5-model-v1-analysis.json.

Следующий gate: stateI5 на неизменённых173 строках diagnostic; H0/H1/M2, EQUAL_PREFIX1 везде,60owner/15tail, PLE строго без исключений, STOP/reset/fullremount/W1/W2. Build PID637467, dedicated source/build; hardware ещё не начат на момент этой записи. После PASS — frozen3-task AgentOps pair C0/M1, тот же golden bundle и source/trajectory strict, без profiler/HASH. Недостающий helper guard обнаружен и исправлен на NC до hardware; финальный AgentOps archive11646B SHA21ed39ccf3cae763b37bc80cc8eae4e6101baa4c0b04fa9c3e34cad8bc844d23, manifest29e0a00170b8bba4c186b45403f4f711184c4e2ee010f1596cf1d2543d44d00c. Никакого продвижения mixer в прод пока нет.


### Mixer I6: завершена квалификация перед публикацией

State run20261204-063706: H0/H1/M2,16requests/arm,15normal, original10 frozen exact. Все60owner+15tail H1/M2 полностью совпадают, включая PLE без исключений. STOP bounded, reset, full6144/read0 remount, фактические W1=1 на трёх запросах и W2=263 на C04. Diagnostic ELFaf804177…, unchanged173-line hash bodydcf04cf4; performance на нём не оценивается. Job/lease0, I5 restored. Archive199879B SHA7c538d1fa83e4f139853cd25d00daacd4821f8a9367b34767cfd5d39e2a58d78; summary8ad013b8b06b3f72bd265fcba0dd5a5935587a5ac1cc846334015de7a252992f.

AgentOps run20261204-064740: один perfELF37d54452, C0/M1, EQUAL1/HASH0/NODES0, unchanged golden bundlee6d76348 and same placement15887. Все3/3 задачи в обоих arms прошли. parser-hold143.543534→142.967947s (7turns), tokenizer-spans150.087800→147.756587s (5turns), runconfig-atomic149.680806→148.413062s (12turns). Total443.312140→439.137595s (−0.9417%). Same application trajectories except provider IDs, identical final sources,0 tool argument errors. Это один paired AgentOps gate; общий статистически установленный task speedup не заявляется. Вместе с обоими порядками native ABBA и strict state — основание продвинуть ограниченную exact decode оптимизацию.

Job/lease0, actual I5 ELF/health/auth smoke restored. Archive3638018B SHA94153454dcc42f084013d6ae416fd2fe5f1e2ec6f2c4f0fdbf06ab3e345613fb,827files. Public analyzer544e8912830d48dae36a728c2ebce3cc9a79dfea79cd2e84e6ff982bf67d2233 replayed всех3 gates; реальные corrupted token и committed-PLE negative controls отвергнуты. Runtime6files exactly patchf7f86430127b5c540c443876632b352d998ad66d540af49c12bc4bb2632fe3c1; generateb3489fc47462576333b17a93435cb12329e5b72e465615c701b93c1c738d87ef. На момент записи main/prod ещёI5; promotion требует canonical archive parity и ELF37d54452.

Параллельно только наNC подготовлены следующие discriminators, без смешивания с timed hardware: COW source54b27279/host4772+101+158fail-injection+sanitizerPASS; сначала новыйELF flag0 противстарого, затем isolated retained-save. Его более консервативный logical charge может менять FIFO/resume, поэтому нельзя универсально объявлять COW exact при любом memory pressure. Routing I5 diagnostic launched657267; trace-off/on, graceful QUIT перед чтением binary trace, fixed original10 +actualW1. Это измерение all-hit visits, не speed test и не новый profile.

Stage-II source/ledger revision: прежний split14/25/37 −158MiB предполагал полный retire PP и замораживал старые dense/session allocations. Новый source пересчёт ещё не hardware fit. Existing STRATA_VERIFY_NO_PCIE_STAGING может убрать около394MiB поздних verifier buffers при NO_PCIE_GROUP, но не увеличивает уже прошедший initial admission. Official Unsloth UD-IQ2_XS header-only audit pinnedf5d175de2cf7f720d45d6064019a81fcf056e986: routed39.379883GiB, GU IQ2_S40/IQ2_XXS8, downIQ4_NL24/Q2_023/Q5_01. Original UD non-experts предполагаются сохранёнными. Это byte-only frontier, без загрузки expert checkpoint/quality/fit и без доказанной BF16 conversion chain; не считать новым baseline. Подробные воспроизводимые artifacts сохранены, веса пока не меняются.


### Actual UD routing discriminator — all-hit visits не равны entry hit rate

Run mtp-serve-run-20261204-071200, qualified I5ELF2aa8/EQUAL1/MIXER0, trace-off/on, original10+actualW1 request. Все22 output/protocol/MTP exact; gracefulQUIT exit0 before trace parse, job/lease0/I5restored. Binary trace30464rows×88B, SHAfd6f9741a15a3fc271ba4530c0457a20e2f6dd11a5e5dd0f9a46c6e86cd00e92. Static membership15887slots reconstructed from actual profile/fill receipts; per-request unique CPU miss groups exactly match CPU_VIEW.distinct. Child/MTP-drafter/prefill routing IDs absent; all senior rejected rows included. Timing instrumentation excluded from all speed claims.

C04 senior demand264320entries/13216callbacks:234172hits (88.594128%),3930all-hit callbacks (29.736683%),26472distinct CPU groups. Whole11-request diagnostic total87.685%entryhit/28.347%all-hit callbacks. Repeated owner2 visit4 coverage is complete (no child substitution): W2 hit84.9657%, all-hit18.8880% (3939callbacks); wholevisit4 **0/305** all-hit. Six whole-visit all-hit counts [15/173,0/173,0/173,3/305,0/305,0/305]. Therefore wholesale no-doorbell visit bypass has no measured opportunity on the dominant repeated owner2 in this workload; per-layer miss-only protocol remains separate and requires correct mailbox/commit/PLE semantics. No new expert profile trained or installed.

Archive583993B SHA3561f6ac2bbcc2a95d393c3475a9143503dcd4253f3402cc5e8912ee605a7b23,52files. Parser and input hashes in routing-i5-model-v1-raw/run/01-R1/routing-analysis.json. One-shotC04 remains41/43; demand sample not broad AgentOps traffic.

Full-residency-split-i5-audit-v1 frozen92896B SHA716097222b950798e885bb4c530d216974ed2b6d87d341889e0aa2f16ab236d0. Root read/reviewed: source-based bestcut13/25/37 still−222MiB onowner1 after measured wholePPretire, or−91MiB with requested NO_PCIE savings; alternatepricing−214/−83MiB, notHIPfit proof. Current PP-zero initial admission stillaggregate−5438MiB with originalreserves. No split/credit guard removed. Nextmemorydiscriminator existingNO_PCIE_STAGING1, sameELF/placement9verifiers2/3/3/1, requested412874496B saved; actualgloballedger/state hardware pending. OfficialIQ2 all-experts39.38GiB +UDnonexperts still needsphase/admission work; payload notdownloaded.


## Stage II checkpoint: exact empty PCIe staging + HTTP continuation discriminator

I6 remains deployed: efc34d3074911d3922de409c6478380de82c43b0,
ELF37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3.
No new expert checkpoint or placement. No full-residency or zero-doorbell claim.

### no-pcie-i6-state-v1 / native073216

Existing STRATA_VERIFY_NO_PCIE_STAGING=1, only with noPCIe grouping and
zero PCIe fraction. H0flag0/hash0,H1flag0/hash1,N2flag1/hash1; mixer/equal1.
48 requests including STOP/reset, actual W1/W2; all noncancel output/protocol/
MTP fields equal. 60owner+15tail canonical fingerprints exact, including PLE,
no exceptions. Original10 signatures5d73246d unchanged. Slots15887 unchanged.
Nine actual allocations omitted, owner counts2/3/3/1,45874944B each;
requested raw saving412874496B. Physical sysfs freed415215616B atREADY,
415281152B afterwarm,415285248B afterrequests; latter perGPU
92282880/138412032/138432512/46157824B. Physical delta includes allocator
rounding and is not a computed slot count. No timing claim from diagnostics.
Job0/lease0; I6 actualELF/health/authenticated smoke restored.
Archive198193B SHA87d79454083f829883fe300e26091871416eb6d0151e733a823df301c9ff204a.

Active followup no-pcie-i6-model-long-v1 PID681365: ordinary I6 ELF, no state
hash or graph diagnostics. C0flag0/N1flag1 exact11 native requests each, then
L1flag1 unchanged semantic10K/64K/128K/256K+append4096/512/405/141/32/remount.
Bundle11678B SHA2fe93a445d375ac932012ac82e23d59ab232dd269ec7cb9b909def50627681ae,
manifest501f265a2594413065983970b83c15bae1e4f1e463f069ed3001fd10c3c18a50.
Promotion pending this noninstrumented/working-context qualification.

### COW screen072439: positive bounded discriminator, not qualified promotion

O0oldI6/N0newflag0/C1newflag1, candidateELF0ddf58765e018b83961d0a24b996f88dbca10a13478e7240a959d1c54accdda8.
42 outputs/protocol/MTP exact; original10 frozen signatures unchanged.
6112 firstsave293.99ms(newoff) versus296.56ms(on), no gain.
6144 retained childsave178.15→105.49ms, shared122235776B.
Remount+newchildsave TTFT1314.761327→1246.866574ms;
wall1712.871728→1648.196256ms. Single comparison, not ABBA.
No-save append and fullchildreuse show no gain; C04 decode unchanged.
New descriptors add8064B off; COW child accounting adds15310144B at6K,
so memory pressure/FIFO and eventual trajectory still need explicit coverage.
Actual cache admission1→2 unchanged in this screen. No claim for32K or AgentOps.
Job0/lease0/I6restore; archive69080B
SHAe18eb3b50c0d117ba6e55cbc238f7deaa23e78566b8ff629139d080bf3ab9f69.
COW ABBA/state/pressure/AgentOps deferred for larger HTTP loss discriminator.

### New root cause: reasoning-budget STOP destroys live LOOP continuation

Verified source chain: serve/server.py budget break→gen.close()→native STOP
unless DONE consumed; src/program/generate.cpp stop_req sets keep=false,
clears live/live_ancestor. Existing HTTP comment promises prefix continuation
but active live prefix is invalidated at this boundary.
Production server and canonicalI6 server identical:
bf51c1515399951a2ddf0754da3385b6314c1502461778b36165d5b2ce0f85ff.
Actual I6 AgentOps receipts contain two3072-token budget wraps:
parser-hold turn05 rereads full6657 tokens(4096+2561); tokenizer-spans turn04
restores original10364snapshot then reads3090(3072reasoning+18wrap).
These are native engine receipts, not merely aggregate HTTP metrics.
Prompt_ms sums initial plus internal continuation PP. First_output_s is
not an exact first-leg PP measurement. API predicted_n includes injected
wrap tokens, so dividing it by native decode_ms slightly misstates nativeTG.

Investigate opt-in greedy serial text LOOP native GEN cap at the same
reasoning boundary, consume natural DONE, then append the unchanged wrap.
Maintain max_tokens/reasoningbudget/toolforce/cancel/parser/detok semantics.
Early reasoning end and dirty tokenizer/parser boundary need transparent
continuation. Natural cap may change terminal W1/W2 arithmetic/acceptance:
Python tests alone cannot establish numerical equivalence. NC-only agent
prototype; original server/engine untouched. Hardware discriminator then
real3-task checkout→patch→tests gate required before publishing.

Official IQ2 metadata/fit audit remains preserved,17.46MB component ranges
prepared but not downloaded. Full42GB expert transfer deferred: current
admission still fails/arena512 masks permanent experts; a temporary whole
prefill arena loan requires a correct lifecycle implementation first.


### I7 no-PCIe qualification completed; publication/cutover next

no-pcie-i6-model-long-v1 native074255: C0/N1 ordinary engine22 exact
requests, W1/W2/resume/MTP unchanged; L1 fresh256K context and10/10 semantic
checks passed. All5 append sizes and remount32 passed. Both job andlease0,
I6 ELF/health/authenticated smoke restored. Weights/slots/profile/reserves unchanged.
Archive82484B SHAab75536e37f4dc0678a83d297f570be45f9c63cbf1b01d9e65d7f0cb8db1a63f.
Public analyze_no_pcie_staging.py replayed actual state/physical ledgers/ordinary
outputs and long semantic receipts. CorruptedPLE and inconsistentphysicalfree
negative checks rejected. Fresh256K does not mean full393216 qualification.
No newAgentOps timing claim: existing3-taskI6 qualification is inherited for
this unused-allocation-only change; native ELF, arithmetic and placement unchanged.

Actual long run metrics (milliseconds; warm weights/cold prefix, one observation):
- cold-10240: PP 22832.3, TG 408.5, TTFT 22837.45373199781, wall 23244.67919399467.
- live-4096: PP 15467.2, TG 394.5, TTFT 15472.249738995743, wall 15865.538197002024.
- live-512: PP 4435.0, TG 390.6, TTFT 4439.6358680023695, wall 4828.910069998528.
- live-405: PP 3960.8, TG 393.1, TTFT 3964.903262000007, wall 4356.74429100618.
- live-141: PP 2478.8, TG 393.7, TTFT 2483.740151001257, wall 2876.160763997177.
- live-32: PP 1110.9, TG 391.4, TTFT 1116.112140000041, wall 1506.2761709996266.
- restored-32: PP 1355.1, TG 390.5, TTFT 1359.938104993489, wall 1749.1192139932537.
- cold-65536: PP 102819.0, TG 636.4, TTFT 102840.14218700031, wall 103475.22800600564.
- cold-131072: PP 200747.3, TG 546.8, TTFT 200789.31973900035, wall 201334.8863880019.
- cold-262144: PP 408266.5, TG 525.3, TTFT 408334.46889100014, wall 408858.5141970034.

Release will add only STRATA_VERIFY_NO_PCIE_STAGING=1. Measuredafterrequests
physicalfreed415285248B; no additionalexpert slots admitted and no TG gain inferred.


### I7 deployed / next HTTP hardware screen

Main75756bf802c043fb3530e46421e8adf31f1771b1,tree185dc1967e47e3a2960d926d5abb1bb382865afd.
Canonical4974files matched publishedarchive; rebuild19.7087s, ELF37d54452
unchanged bit-for-bit, kernel6a14e454 unchanged. Config197bd8add47f9e7e7b24c29a671837f76aa2ed7f492ff15ed071807d5daf40ec;
Composebf2a22c4c5016c866d509b8aa3d6cfd0e9c384a0e756b1e9ba5ee6b867bad9f4;
qualification9ea2dac96c0afa1b167ab65a4bb7ca51b29e85d401919df16163f37de25a9a55.
Releasegfx906-ud-loopfast-i7-75756bf8-20261203. ActualELF/noPCIflag/all9omissions/
slots4271,4004,3992,3620/mixer/equal/context393216/T2/MTPW2 verified.
Health/auth401/oldB3alias19tokensstop passed. Deployment0.
Receiptdeploy-i7-75756bf8-20261204T050907Z; rollbackComposebefore-ud-i7 sameid.
Productionarchive19942B SHA20c53a767be574c6f3a10bf65fa552105b94403de3678ac919f396e095c70910.

Active http-budget-i7-screen-v1: C0 originalserver vs N1 opt-in candidate
e6f87ae43a330dd0077395154b4f2e7d3f64dbe499da2407799d42c14a537d51, sameI7ELF/
noPCI1/mixer1/equal1 and original first5parser-hold requests. No tools executed.
Sourcepatchce4792d76f86c986ab52c6024a1954e15f6eee71e7f3a20aff662bc817d32690;
18newhost+37oldregressionsPASS. Per-native-DONE lab observer only, no generator
wrapping. Actual secondleg read19vs6657 is the hardwarediscriminator, notyetresult.
Bundled258ce441012dcfc0492acb9bb306aa49cc7c8bda681d8cb12b4604e48947049,
manifest8d20fff5789cd7c2227b510ffb9277cb930881c0078d4177c215f53c2b52425c.
Serveroptimization defaultoff, greedyserialnativeLOOP/textonly; cfg.env selector
readsactualengineenv. Sampled/vision/batch unchanged. Quality/AgentOps pending.


### HTTP natural DONE: measured screen081132, real AgentOps082121 active

Same I7 native ELF37d/noPCI1/equal1/mixer1; original serverbf51 versus
candidatee6f87ae4, flag STRATA_HTTP_BUDGET_NATURAL_DONE=1. Frozen first5
parser-hold requests with recorded tool results; no tools executed in screen.
First4 canonicalmessages match original I6. Target5 API message including
reasoning/tool arguments exact,3181 API tokens. HTTP91.595495388→75.145602019s
(−17.959%); prompt23464.6→6958.6ms; decode68113.7→68170.0ms, no decode gain.
Native second leg read6657→19, cache0→6638, PP17739.8→1115.3ms.
Control firstleg3073/cancel; candidate3072/length then unchanged wrap.
MTP accepted1414→1412 of1748, so do not infer GPU state/bitexactness.
Both job/lease0 and actual I7 production restored. Archive355750B,
SHAb6a45700b68f59499748b77f94a869409cc09adbbbb40ef5a7508dae8b370c64.

Active real3-task checkout→patch→tests-pass:
http-budget-i7-agentops-v1, PID702999, run082121.
C0 original server/N1 candidate; ordinary production native ELF and no DONE
observer. All3 tasks required to pass; application trajectories/source hashes
recorded separately. Bundle142588B,
SHAafca74e5ffa7c6c3366894cbbd671c9e9db3744779ba25e4593ccdc240fe0997,
manifest5a9800bb16a74a37117c6ea55542ef192dd06a9bc6ce5412b21348bc2385de5f.
Control parser143.2688s/7turn and tokenizer148.1620s/5turn passed; runconfig
still active at checkpoint. No promotion until complete quality result.

### Stage II memory/lifetime followup: retain qualified checkpoint

Updated full-residency-kv-lifetime-i6-audit-v1 uses actual noPCI afterrequest
physical ledger plus older measured whole-PP-retire delta (projection, not fit).
3120 six-visit splits recomputed deterministically. Best13/25/37 owner1 remains
−94.465MiB at KV32768, or−32.297MiB at existingminimumKV20480. Key-onlylate
foreign PLE release26.5625MiB/secondary would still leave−5.735MiB.
FullforeignPLE39.2578MiB/secondary gives only+6.961MiB hypothetical margin.
Initial admission still fails with unchanged reserves. No all-resident claim.
KV20480 retains logical393216/hostKV/format, but can increase PCIe misses;
no hardware/quality result yet. PP LoopRows are separate from Prefill::relayout
and must also participate in any future phase loan; preserve native/trial/tail
and MTP state. Full object destruction costs about0.34s/toolturn and is closed
as production path. Retained-object arena must account actual refill bytes.

Two independent default-off source prototypes, not built or GPU-tested:
- foreign-ple-key-late-i6-v1: STRATA_UD_FOREIGN_PLE_KEY_LATE,
  native Q8 PLE key only, after original admission/allocation before every
  graph capture; original shared canonical arena retained. Requested
  83558400B across3foreignowners. Patch40dd861b2e97647d68275a5c09364c0f8c76a27799e6c36d45a4fbb1fe9bb233.
  23 extracted host API ASan/UBSan cases pass, not HIP proof.
- gemm-unused-workspace-i6-v1: STRATA_GFX906_SKIP_UNUSED_GEMM_WS,
  only ownedserial Prefill32MiB+256B perowner, unchanged bytes_needed/admission
  and relayout. Requested134218752B total, NOT additive to fullPPretire.
  Patchf8ea1c47f766cc3d4387ec23cd82b54ab751c6494db5d578c258298658beb757.
  Root read Gemm::init_external: nullptr/0 merely stored and passed to no-op
  compatibility cublasSetWorkspace. Actual I7 flags.make has
  STRATA_HIP_GFX906 and neither HIPBLASLT_AVAILABLE nor ROCBLAS_AVAILABLE.
  Both candidates must preserve slots/identities/state; physical ledger TBD.

Single NC subagent audits next HTTP turn cache loss. Canonical current input
3567 tokenprefix is retained in nextprompt6834. Re-encoded full reasoning+wrap
ends at6647, while actual native synthetic checkpoint6657 contains3072 raw
generated+18wrap tokens. This proves identity mismatch potential, not which
raw-token BPE/parser normalization caused every token. Raw native T IDs absent.
strata_checkpoint=false currently also skips restore and clears live; it is
not a save-only switch. Lower snapshotmin1024 is a cheap numerical fallback
discriminator; generation-aware token identity preservation is separate.


### I8 qualification complete — integrate/publish next

http-budget-i7-agentops-v1 native082121 finished job0/lease0; I7 restored with
actualELF/health/authenticated smoke. Both arms3/3 tasks, zero argument errors.
Actual tests-pass seconds:
- parser-hold143.231681416→126.399921488 (7→7turn, exacttrajectory/source).
- tokenizer-spans148.121874841→139.126171077 (5→6turn, trajectory/sourcebytes
  differ; root reviewed actualpatch, ASTidentical and commentsdiffer).
- runconfig-atomic149.326455317→148.530206064 (12→12turn, exacttrajectory/source).
Total440.680011574→414.056298629s, ratio0.93958493182 (−6.0415%, onepair).
The main mechanism is less PP: parser65996.3→49211.8ms and tokenizer
60137.9→50956.1ms. Decode is not the claimed improvement.
Archive3789947B SHA f6d904f29d5fe6cc3dbb060aeb892c50669d780bc435d747895109f9bfd199b6,
836files, verified after NC transfer. Public analyzer checks rawDONE fields
against parsedstats; corruptedread count negative gate rejected.
Analysis SHA74a2629de4237c02fcaccc4c6a9f33f8ffb65dbcddfc675a4c4c3b4b03d5ad45.
No fullnative state parity claim, changedMTP acceptance expected.
NativeELF and quant/placement/context remain I7; long256K gate inherited.
Promote with immutable release-specific server.py overlay and budgetflag1;
hostbasePython remains rollback source. Main/build/deploy not yet completed.

Followup actual canonical tokenaudit archive39735B
SHAe883ea86b9952dbb6fdfafb589bd2956363430689458f7a0de60d802944c65ce.
Raw synthetic6657 vs canonical6647 confirmed; rawT firstmismatch NOT_PROVEN.
Next discriminator min1024 or guarded retained rawprefix through reasoning,
not tool XML. Never label changedtokenization exact.

Official IQ2 bounded component fetched on NC:30 exactHTTP206 ranges,
17459200B,10 guardedexpertblobs,5formatpairs. FixtureSHA
f9853a2739126fe2aeca94c77da9f4ce36a4f21ec54d61a4c706d40694a98c33;
miniGGUF17460640B SHA1b1ef95fa08400162246e8ea978bfe441cd9d2447da73a856e1006249e63ca49.
All localhashes/guards verified, no requantization. GPU/qualityNOT_RUN,
no full42GB download or productioncheckpointchange.
Memory-retain-i7-build-input prepared4842B
SHAdce5c17d06a728020e07a51b86f4744a25336c236a140657e20859aba06860f7;
builder641a5a7f5f660612a4fde7ecd2ed74b66fc332007ffd97160ae1d862010f5ac3.
Two independent flagsdefaultoff; notbuilt/GPUtested at checkpoint.


### I8 production verified; next cache threshold and retained-memory builds

Mainfb436c1a824f372e333641ab245ffe983dfffdd9, tree5178a10b300ea177bb7c3d333fbab3ba6ca99294.
Canonical4976files match publishedarchive; build20.3384s/exit0. NativeELF37d54452
and kernel6a14e454 unchanged. HTTP servere6f87ae4 immutableoverlay enabled via
config STRATA_HTTP_BUDGET_NATURAL_DONE=1. Actual server mount/fileSHA and native
/proc ELF/env/CLI verified; original hostserverbf51 retained for rollback.
Config5a2a56d1c6c201573c28f584f42b20986254ff9b4b8ea8831b1788327f4a849d;
Compose7a879afd0b55d9f858f1eaab4bd4af5d0009d6f4a27e56efe43f3463be253070;
qualification97091f31cbe8fa7e51e3cc3524523e0c0fb112128048b80375641d4769babd30.
Releasegfx906-ud-loopfast-i8-fb436c1a-20261203. Deploy0,
receiptdeploy-i8-fb436c1a-20261204T054405Z,
rollbackcompose.yaml.before-ud-i8-fb436c1a-20261204T054405Z→I7.
Health/auth401/oldB3alias19tokensstop passed; separate greedy budget32 smoke
engaged naturalDONE cap32/generated32/actionwrap,128tokens/length. This smoke
is a dispatch check, not a reasoning-quality benchmark. T2/4owners/6visits/
configured393216/MTPW2/slots4271,4004,3992,3620/mixer/equal/noPCI verified.
Productionreceiptarchive153440B SHA12f245f1e34e1d427c7dc95a872c8a58f73f55aeaa24d08a0d45214b9f531d33,
23files; archivedactualservercode and whitelistedreceipts, noCompose/config/env.

Active CPU-only build ud-memory-retain-i7-v1 PID719067 on priorcanonicalI7
(same native sourceasI8), two independent opt-in memorypatches default0.
No GPUbenchmark overlaps thisbuild. CandidateELF/state/ledger pending.
Prepared next http-cache-min-i8-screen-v1 bundle34287B
SHA8b8157ddc3682c485c1474bfcba267b56f53c67897ddc215f45b1e4b5b56c6b4,
manifest8335812ff8cb0f9b9ac8aa47b0af72ddd6dff25a3855dc5f73d5e339a8ecbb05.
N0min4096/K1min1024 on I8;7frozenparserrequests/no tools, expectedturn06
restore3567/read3267 instead0/6834. Capture actual GEN-input IDs via ordinary
function returning originalgenerator unchanged, no yield wrapper. Await independent
review and completion ofbuild before GPUlease. No thresholdchangeinprod.
Generation-identity-cache-audit-v1 archive13950B
SHA24b6d546b6c9d3459e56cdc1cf084c86057e53a2633d25a4fba7218b9a6eac3a:
28hostguardsPASS on synthetic ordinary-token splits. Actualraweligibility
NOT_AVAILABLE untilGENinput capture. Samebytes alone insufficient; plain/special
boundaries, actual emitted fields/callID/provenance/engineepoch required. Native
prompt6844 versuscanonical6834 requires honest usage/accounting on any rewrite.


### I8 continuation discriminator084903 and exact reasoning-literal root cause

http-cache-min-i8-screen-v1 run084903 completed job0/lease0/I8restore.
Seven original parser requests, recorded tool results; no tools executed.
Same I8 server/native/flags, only snapshot minimum4096→1024.
Turn06 HTTP19.471880337→15.174204230s; PP17884.1→13585.1ms;
read6834→3267, restore0→3567; same canonical targetmessage/finish.
Seven-turn HTTP124.123480431→120.714488166s (−2.746%, onepair).
Extra early saves consume part of the target-turn benefit. No AgentOps
qualification or production minimumchange. Artifact160files/526259B,
SHA1178310315d8744a0b4f3e0fa8d916b4a16022909004527577762d7e8245d9ac.

Actual second GEN6657 IDs captured without generator wrapping/advancing.
File SHA127cb2fcbd790ade52da3938b3c5b5ab4f0613a4a934b853293eed1a134a2501.
Strict unchanged generation-identity guard REJECTS this actual fixture:
special_marker_signature_changed. Do not weaken the guard; alias proposal
is closed for this fixture. Prior28 hostcases tested synthetic cases only.
Root and independent agent reproduced first mismatch at4961. Old canonical
input inserts9 type4 tool_call tokens248058 inside quoted reasoning, where
native generation emitted ordinary text. Equal25818 decoded bytes alone
was insufficient. frontend.mark_think_literals excludes TOOL_LITERAL_TAGS
from plain spans for all assistant fields, including reasoning_content.

Narrow reasoning-only tool-literal plain counterfactual gives nextprompt6844
instead6834; its first6657 IDs exactly equal actual raw GEN input, tail187.
Visible text unchanged. Real tool XML, assistantcontent and userfields must
retain old policy. This is a numerical model-input policy, not a bitexact
runtime optimization. Candidate is per-model/defaultfalse and independent
of sampling/budget. Host34tests pass including actual IDs, model switch,
counter_for/unloadedmodel, real count_tokens, original cancel/budget/forcedtools.
Native _run/generate/prepare/serve unchanged. Hardware and realAgentOps pending.
Next screen must keep cache minimum4096 on BOTH arms to separate mechanisms.

### Retained-memory candidates compiled; diagnostic hardware085957 active

Ordinary sourcecandidate built102.984s/0, ELF
13aa73a8518c76cf6e9156f36311f21e3083c77ec82e01208dd10c642e8481ce.
Two defaultoff flags independent: foreign PLE key late and unusedGEMM workspace.
Existing native source I7==I8; no cache admission/arithmetic changes intended.
Diagnostic build81.921s/0, ELF
907c8e778466fe745496525dc6a54d98ac6cd460c7ed8d99ae15d61981f12306;
unchanged173-line committed-state body SHA
dcf04cf431e998a37d28bd5a9c92e54b1593ec9d32bf6294ba38d151fcb139da.

memory-retain-i8-state-v1 run085957 PID729342: B4both first, thenH0baseline
without hash/H1baseline with hash/P2PLEonly/G3workspaceonly.16requests/arm,
15normal plus realSTOP, W1/W2/reset/fullEqual. First B4 completed with original
10 signatures and60owner/15tail hashes exact, including PLE, no exceptions.
Other arms and actualphysical savings still pending. Diagnostics excluded
from timing claims. Expectedrequestfrees83558400B+134218752B are not measured
physical savings yet; workspace is already included in wholePPretire, so do
not double-count it in fullresidency projections. Same original slots15887.
No builds/extraction/compression run concurrently with GPU experiment.
Bundle23529B SHA55c7b1815a19212fe851b1af12c482859923c1cd7795e02de5e0105842ae7a96,
manifestd7490ac829000294df8c33135bec183806a74959a028338703e47c47f2a0c451.


### Retained-memory085957 PASS; serialization hardware091613 active

memory-retain-i8-state-v1 completed all5armsB4/H0/H1/P2/G3, job0/lease0,
I8 restored healthy/authenticated/actualELF37d. All75normal outputs/protocol/MTP
match (5actual STOP checked separately). Every enabled arm60owner/15tail canonical
hashes strict exact includingPLE; noexceptions, actualW1/W2/fullEqual/reset.
Original10 signatures andstate unchanged. One KFD engine perphysical ledger.
Measuredafterrequests freegain versusH1:
- PLEonly: [12288,29392896,29360128,29380608]B; total88145920B.
- Workspaceonly: [35622912,35655680,35622912,35655680]B; total142557184B.
- Both: [35672064,65011712,64995328,64999424]B; total230678528B(~220MiB).
Requestedfrees217777152B differ from actualdriverallocationgranularity.
Slots15887 unchanged; no throughput or fullfit claim. Workspace saving is NOT
additive to oldwholePPretire. Receiptarchive323036B/105files
SHAb10df7d3421096c22736ec395eaae7fa68e3c72cb3fd46b4a59620234c9b1255.
Ordinary13aa model-long gate prepared but NOTRUN; source notyetpublished.

Frozenreasoningcandidate source server9a591aa2/frontendf68254d4,
34hosttests independently repeated byroot PASS. Artifact202534B
SHA30bacf4100c0e8464884648e9a0875d52450bd460d02efc92a8fd1b3e0f59bfc.
Screenhttp-reasoning-plain-i8-screen-v1 PID737730/run091613 active:
same twooverlaysC0false/R1true; solemodelpolicychange, minimum4096both,
ordinaryI8ELF37d. Sevenfrozenrequests/no actualtools. Bothrawobserversreturn
originalgeneratorunchanged. Independentreview no blockers. Bundle194216B
SHA693d3a936652a4f370178c9815b39fd23ba319eb7ef0e27012ec5ea5be08faf1,
manifest3cbab3c72cf09e3a519539a8150a4a0c2055628aefcc47b7a6d95efb32e81f6c.
Real3task numericalgate prepared170324B
SHA12f9ce61db5ac26f9c00838497feb89f24512299492163bb4f270507815d1546,
manifest7bf71473427eb34652b5c2aa4fd5ac6cfa6ca4adf9cf7b2c184dd1261d605efb;
notrun beforepositive restoredscreen.

New source discriminator: actualI3trace native/prefill/indexerRoPE TAB=false,
currentI8modelconfig omits STRATA_ROPE_TABLE; rootread soleactiveKFDpid734316
alsoUNSET. Candidatealternative to mappedtable: currentnative_rope/indexer
paths may neverread96MiB/card Sessioncos/sin. Sourceconsumer/ownershipproof
anddefaultoff no-unused-table prototype inprogress, nohardwareclaim. Never
switchTABLE1 orrecomputeangles justtomakebenchmarkmeaningful. Existing
session_release qsa_ord0 indexingissue recorded separately, notsilentlymixed.

### Reasoning literal screen: measured live-prefix win, original validator error retained

Run091613 completed all14 HTTP requests. All7 assistant messages/finishes equal
between C0/R1 and frozen history. Target request: HTTP19.598232257→4.177364848s,
PP18009.5→2622.5ms, native read6834→97, reused0→6747. Target69generated and
MTP32/36 both. Seven-request HTTP total124.387627051→109.174267458s
(−12.2306%). These are replay requests, not actual tools or AgentOps success.

Original job/lease exited1: checker expected read187@6657 snapshot, but native
correctly reused a LONGER live prefix6747. Original failure is retained, SHA
b1534841a7a748ac85267bd1f3489403e163d4264097433e64ffd0de48dcf688.
Source proof: input6657 + generated91 − first uncommitted output1 = live6747;
next GEN requires std::equal for the whole live prefix. Normal DONE preserves
live; STOP clears it. No identity guard weakened. Independent raw-DONE analyzer
checks the exact known failure, source/config pins, live equation and all7 messages;
3 negative corruptions rejected. I8 restored healthy/authenticated/actualELF37d.
Archive686401B/159files SHAb084eea76d9bd9f8bbc9f2655c2082c3da744463c7d858369d4af4115888080b.

Public analyzer source3c43bdc168dab0f7c67056c07b20ee58347474579286221811b749fbf014af49,
screen resultf8bd14dd909a35aaec531966e6837f03c43ec280866d65c1527ed673304d2441.
Public tiny-tokenizer regression8PASS; previously reviewed34host tests alsoPASS.
Corrected screen-v2 recipe prepared, NOTRUN; no need to rerun all14 requests merely
to change validator status. Actual AgentOps-v2 is a separate ordinary-service gate.

Real3task http-reasoning-plain-i8-agentops-v2 active run092641/PID743848,
bundlee7e735ff598df9d59f670fe1528c8798eb752d2b756858483f4efa17feda7fc4,
manifest22cc868eb533576d575ec376cdf8fb18b0950b9744753765bcc8044a2c7bb5ff.
Prerequisite permits only the pinned snapshot-expectation error plus independent
raw proof and successful production restore. C0 all3passed, zero argument errors.
Candidate parser passed111.358230541s vs126.829900916, same7turns. Remaining tasks
pending at this checkpoint; no promotion before all3 qualify. Both arms use same
I8ELF/candidatePython overlays; sole delta per-model reasoning_tool_literals_plain.

### Next memory gate: combine three unused allocations before one expensive long test

RoPE candidate frozen c0370cb0bd29487efa91ceb628382f5928d66e1831a347de1be655bf308e0fd3,
3source files +185/−3. Flag STRATA_UD_UNUSED_ROPE_TABLE defaultoff. Currentnative
TAB=false consumes no cos/sin tables; remove96MiB/owner from Session, preserve
original admission with touched GPU hold, release after PP/MTP/trial allocations
and before native LOOP capture. Every qsa_ord0+j plus draft pointer checked null.
32guard/carve+90size+14hold lifecycle host cases PASS; HIP/hardware NOTRUN.
No kernel math, TABLE policy, context capacity or expert identity change intended.

Combined frozen source A/unused-memory-i8-source-v1 includes this plus PLE-late
and unusedGEMM. Exact apply/reverse bytes verified outside ancestorGit. Native
generate455f6b7aef43301ebb71bd17837eb8c229051ffb9d6c7f83fab22ac99de4b3b1;
combined diff8581938dd4b645652fce8806e00f87fe49a4dc20990b835b935185c6d80dfb2f.
Diagnostic body unchanged, relocated generate4e8865a7bcf91cfefae55d1a31b6d4bad6081697f94148a4edd440742ebf8cd9.
Source tar833556B SHA88c5ce6dd348cd5716805e2755a463f4d2752ee8883cf08529d1973360ed1225.
Build jobs prepared only. No MI50 builds/extraction/compression while AgentOps lease
is active. Next: normal+diagnostic build, baseline/PLE+WS/all3 state discrimination,
then ordinary22 and ten long semantic checks through256K on full candidate.
Existing two-patch ordinary/long recipe deliberately NOTRUN to avoid duplicate
expensive gates; neither memory candidate is yet production-qualified.

### Fresh donor delta checked while GPU qualification runs

NInfer advanced d9ff6806→5e19e3d50f57efc8e54cb80f3bf32d068235634f.
Four new commits add frontend tool-call stop/penalty protection/reasoning-effort-off,
and Windows EcoQoS/overlapped reads/spill warning. No new gfx906 kernel or LOOP
scheduling mechanism in this delta. Not blindly merged into our input policy.
Pinned compare A/ninfer-delta-i8-v1/compare.json SHA
affdbbb191a1b976e678e36efcf04f12a5643127111ec800a9a978e9b7e6f90c.
Slider e494c4da, Unsloth f5d175de, alesha aebf1cfa, Capy c95b81ef unchanged.


### I9 qualification complete: real tasks preserve result, total −4.18%

Actual ordinary AgentOps run092641 completed job0/lease0; I8 restored healthy,
API auth smoke and actualELF37d verified. Both arms3/3passed with identical
application trajectories and final source bytes; zero tool-argument errors.
Parser126.829900916→111.358230541s (7/7turns), tokenizer140.005562131→139.172557179s
(6/6), runconfig149.949719086→148.832975326s (12/12).
Sum tests-pass416.785182133→399.363763046s, ratio0.9582004835 (−4.17995%).
One real-task pair, not a distribution estimate. ParserPP49630.7→34217.7ms;
TG75126.4→75060.0ms. The causal win is serialization/prefix reuse, not decode.

Archive3841191B/843files SHA5c5749ffff29798a5d8240bf986a93e55e26c5b7e948667b1a1552406f685e0a;
all extracted hashes independently verified. Complete public analyzer result
6d847098e545facfbc197c06a77da9bc6f4263947c2ba0989f44d91346f35cd9.
Original screen validator failure remains explicit; no arbitrary failure accepted.
Integrated candidate server9a591/frontendf682, public8 regressions and public
receipt analyzer3c43. Repo import path8PASS plus prior naturalDONE18PASS;
git diff --check PASS. Default false, model configuration opt-in true only after
qualification. Source guard/count_tokens/model-switch tests cover this numerical
policy; native ELF/context and existing256K qualification inherited unchanged.

Publish/build/release preparation next. Release must carry BOTH immutable Python
overlays; ELF alone cannot identify this HTTP change. Host checkout serverbf51
and frontendb2 remain unchanged; rollback selects existing I8 Compose/servere6.
No memory candidate enabled in I9. New three-allocation hardware gate follows
with current production restored between experiments.

### I9 main/build/deploy completed; current production baseline

Main9753c18f43c7e967057eb37ae7a0159d0129f790/tree85fbfc329ffad01b74fc1917f38c76a623c9b3db,
parentfb436c1a. Six intended files only, push remote main rechecked. Fresh canonical
source4978files matches Git archive; build19.4815s/0. NativeELF37d54452 and
kernel6a14e454 byte-identical to I8. Build source receipt
fb71e8b3918135f94e16327721d35b65163fb6a64f9380527cdaa95f157e3231.

Release /home/radneon/strata/releases/gfx906-ud-loopfast-i9-9753c18f-20261203,
config957b8c8610309a0b04edc82ca9cb48f9238b0dc5ea704b900c6a663ad4117ce9,
Compose7f8a7284788a888b9fe294f92a39d96488b459e2ee0a926f99e3be30aaa1c716,
qualification0c96833c13a292d407d1e9636165da7a5ebedbb34fa26e46e11c267eb715c669.
Deploy0 receipt deploy-i9-9753c18f-20261204T064701Z. Actual engine SHA37d verified,
health/auth401/model+oldalias19tokensstop PASS. Actual readonly server9a591 and
frontendf682 overlays verified; original host files unchanged. Production HTTP
count_tokens69 vs oldpolicy66 proves selected model policy, naturalDONE budget32
also exercised. T2/four owners/six visits/MTPW2/393216/YaRN and slots15887 intact.
Rollback compose.yaml.before-ud-i9-9753c18f-20261204T064702Z restores I8.

Whitelisted production archive182644B/24files SHA
57ad9386bf188df246bed64ed7ad7fae8aa752561098a182d5b0e227c36fdb9c,
all hashes verified on NC. No Compose/env/weights exported.
Normal three-unused-allocation build detached PID758936 now runs on MI50 with
noGPU passed, constrained CPU16–19; no GPU experiment overlaps build. Source
remains I8 native (identical to I9), candidate manifest pins6files. Production
stays I9 while builds finish; no memory candidate has yet been deployed.

### I10 candidate: three unused allocations, physical and state gate complete

Frozen six-source candidate built on the identical I8/I9 native base. Ordinary
ELF7a1bf284429644dab4eddc20df6f0bc91577db86d465e56caec8f0717d27a0bd;
diagnostic05c0b89eef908ee94c857bc8f99fb83b997d3f5fdb91174c556744dd1310d1a5.
Kernel archive6a14 unchanged. Both constrained noGPU builds succeeded before the
next GPU lease. Source receipt normal e2ce3a26c3e8a33d382f23c955c068a915165630c859ef1751de6eaefa11dd42;
diagnostic77089c5773ef2cb3e986542fefef43caf7b6d02e66fc3734dd68ab75870756db.

unused-memory-i9-state-v1 run095429 completed job0/lease0 and restored I9 actual
ELF/overlays/healthy/authenticated. H0 alloff/hashoff; H1 PLE+workspace/hashon;
R2 adds unused RoPE/hashon. All45 noncancel outputs/protocol/MTP exact, three
bounded realSTOP requests and post-cancel reuse correct. Raw committed state
60owner+15tail records identical H1/R2, including every PLE field; no exceptions.
All original I4 ten signatures, mixer graph coverage, actual W1/W2 retained.

Requested omitted/released bytes620430336 total. Sysfs actual physical free gain
R2-H0 after requests633311232B=603.97265625MiB, perowner
[136323072,165642240,165687296,165658624]. Incremental RoPE gain R2-H1
402595840B after requests; each late hold requested/freed100663296B.
Original expert placement/slots[4271,4004,3992,3620] unchanged. Diagnostic timings
excluded. This is verified memory saving, not extra experts, full fit or speed.
Raw archive200548B/77files SHA7498717b579e92b06b9a206dfc8f6b9b32e9678d5e3dd8514f8857e504229cad.
Public analyzer replays raw T/DONE/STOP, all fingerprints and physical ledger;
state result22b46e26d8257c9e8c319acc574c0304197019c36b95caa54a25ab285a44d233.

ordinary22+long10 through256K now active: unused-memory-i9-model-long-v1,
run100532/PID770374, frozen bundle869ae1c0876245d8c243fccb45ee80cbafdb4b84ae8a69beb6efa739193257d6,
manifest448ccf5f139e2b3b9a1c7135d04de2ae08a27354dce8523a40f42455c08df408.
No native/production promotion before this completes. Three existing flags remain
defaultoff. Canonical source patch applied locally with all six exact SHA pins.

### Stage II discriminator refined: stable cache address and prefill loan floor

Original UD full residency still UNPROVED. Best13/25/37 physical projection with
KV20480/wholePPretired/foreignPLElate was owner1 minus5.735MiB; new96MiB omission
would make it positive on paper only. No generic permission to lower reserves.
Final full-cache base and offsets must exist before MTP prepare_chain captures,
not merely before READY. HIP cache grow/VMM is unavailable. The fit probe must
physically copy/touch/readback original payload plus permanent Session/MTP/native
obligations, and explicitly stop before GEN if prefill loans remain unwired.

Current Prefill::take_stage still reserves full393216 INT8KV staging396MiB/owner;
QSA selected scores adds96MiB at fixed sel_batch256, even for append32. Arena512
would retain too much memory for the projected tight owner. LoopRows owns a
separate buffer with row-stride-dependent anchors; pointer-only rebind is wrong.
External PP/LoopRows layout and drain/rebind is the narrow architecture candidate.
Request-bounded KV staging needs its own correctness/quality discriminator.
LoopDeviceWeights already loads each owner's physical slice: no fourfold adapter
duplication exists to remove. That proposed memory shortcut is closed by source.

### Delivery checkpoint and independent borrowed-layout review

Root independently reran frozen LoopRows borrowed-storage host component in an
isolated directory:112 geometry/70 anchor ranges/4 canary/15 reject, plain and
ASan/UBSan PASS. Original owned init and6 arithmetic methods byte-identical.
Root review SHA6e07ae1dd5fdb956800ac9263533723d7d46f05886630e69983ea74c72d4a205.
This proves storage recipe/host guards only, not HIP runtime or physical fit.
Agent prepares a separate startup-only payload/readback and construction/capture
probe, final full cache before captures, inevitable pre-READY/pre-GEN exit.

All64 completed receipt archives currently total39003784B on NC. Drive upload
was attempted through the official upload_file connector with an actual SSH
transfer-produced file; connector rejected before upload: no primary turn
environment is available. No Drive file was created. SSH transfer only permits
its own local_root, not the unavailable ChatGPT workspace; no boundary bypass.
Keep final archive+checksums on NC and retry official upload if environment returns.

### I10 ordinary and long-context qualification complete; integration candidate

unused-memory-i9-model-long-v1 run100532 completed job0/lease0, I9 actualELF37d,
healthy/authenticated API restored. Ordinary C0/alloff and N1/allthree:22 requests
exact in tokens, finish, MTP, resume; both actualW1/W2 run. No diagnostic observers.
C04 TG10623.2→10636.1ms; append32wall1546.728→1541.684ms. Timings essentially
unchanged; only physical-memory benefit is claimed.

Long L1:10/10 semantic checks through10K/64K/128K/256K, append4096/512/405/141/32,
remount32. 256K PP407986.5ms (~642.5inputtok/s), TTFT408057.874ms. Cold-prefix
10K22844.3ms,64K102567.4,128K200740.3. Weights warm; this is not coldSSD loading
and not full393216 evaluation. Native long-chain live32TTFT1343.516ms,
remount32TTFT1370.264ms; ordinary fixture live32TTFT1140.527ms. Context/history
conditions differ; do not compare these as a measured speedup.
Sampled long peak physical VRAM bytes[13594783744,14883213312,14210859008,14141661184].

Archive85814B/62files SHA2c5f6be60c01b9b01291df7a176cf58eda952e99c508d7ff3bd6938426c78bc8;
all extracted hashes verified. Public analyzer2cd961b00e7aa2f47dbb1690f5190b463ea9e0ff90b0e2b6ed6679a2fcebec07;
full analysis e130a3dcebd404e25a2a4e0e74745d57d8b4d559116a2323b754a0d14ead5b08.
Important receipt scope: raw T/RESUME/DONE and STOP transcript exists for diagnostic
state gate; ordinary clients validate the same protocol on reception but retain
parsed rows only. Their source pins cfda6d78/b67f0fcb and input hashes are verified.
Initial new analyzer expected a nonexistent ordinary protocol.jsonl; fixed to
actual recorded schema, not by claiming missing raw data exists. Three independent
negative corruptions (state/token/physical ledger) rejected. No new AgentOps
measurement; exact arithmetic/state allows inheriting qualified I9 task quality.

Independent release review found no blockers. Release preparation9be5d336 and
cutover generator28a7a61f preserve I9 immutable HTTP overlays and rollback stock,
only enable the three qualified native memory flags. Defaultoff and unsupported
geometry/consumer rejection remain. Canonical build must reproduce7a1bf284 ELF
and6a14 kernel archive before promotion; no unqualified patch is enabled.

### I10 main/canonical build/production deployment complete

Source main/runtime6af4178b94189a77d0eaeda1fcc02cdd48dfd72d,
treee5ea37e543f11d5ecd97448ef8e9d23bffac9c27, parent9753c18f.
Nine intended files only; remote main hash rechecked. Canonical4979files verified,
build19.465839s/0, qualified ELF7a1bf284429644dab4eddc20df6f0bc91577db86d465e56caec8f0717d27a0bd
and kernel6a14e454 bit-identical. Build source receipt
4896f9688b44560b9aa596cfff0c5f53476720c6cc16e525292d7ff9b9b60e77.

Release /home/radneon/strata/releases/gfx906-ud-loopfast-i10-6af4178b-20261203,
configf498c94319bac86af3398a5114ba06344c0fe3e53634966b7cb17b49baa9afed,
Compose333cf3c53d1fe84ab4e065626c7ca23a3b26a2dc69fdf030d406b6e5961d8096,
qualification2bf34c76cf1973847ff237518942b9a13d167bad643b60ca2fe76a7716da9ff2.
Deploy0 receipt deploy-i10-6af4178b-20261204T073314Z; rollback
compose.yaml.before-ud-i10-6af4178b-20261204T073314Z restores I9.
Actual /proc ELF7a1b, all model env, three omission/release families with original
slots, readonly server9a591/frontendf682 verified. Healthy/auth401, oldalias19tokens
stop, count_tokens69/old66, naturalDONE budget32 allPASS. T2/four owners/sixvisits,
MTPW2/context393216/15887slots/carry28/joined68; original assets and reserves intact.
Production release requested savings620430336B; independent qualification physical
gain633311232B retained as measurement, not equated to logical malloc byte sum.

Whitelisted production archive185090B/24files SHA
ac629d840d3215716efd0e34bb68765638a4e7ded9c5dc6f6c470f59e2321ff7;
all extracted hashes verified. No Compose/config/env/weight payload exported.
Native sourceR/main-i10-source is the next lab base. Experimental fullcache probe
must restore this release and must distinguish real VRAM/GTT residency from merely
successful allocation/byte readback. Exact interphase sampling barriers proposed.


### I10 original-UD full-cache discriminator: native build and active recovery checkpoint

Root independently reviewed frozen startup probe source/driver/physical barriers.
Canonical native base is I10 6af4178b; source manifest
c18239f3609e127f19766c8480333fc70e240f7f4f0bdaf6956172d7a313fd4a,
patch106669530621b7bd561064361b628063a6fd0f0b33c5e3f3eb64e252817b68ef.
Native build completed112.913s/0, ELF
90a5b0164a6018a4d74252bccc124b9a102de408f6d2354a2db3aaa5274c25b1,
kernel6a14 unchanged. Source receipt5d3def0720a356fa35eb695d42ce510aa45adf23cfa9b42d366724e9760754b5.
Probe cannot reach READY/GEN; no serving or speed qualification.

First lease fullcache-fit-i10-v1/run105703 failed before launching the engine:
historical inner command omitted explicit --no-prefill-borrow required by the
new driver. Original LOOP already forces owned admission internally, but the
probe requires the explicit CLI witness. Preserved failure archive785968B/62files
SHAe331bf127059fcbadfd4dc2a636bfb709144882cb107c559734c1fb2d4f82977.
I10 actual7a1b/health/authenticated smoke restored; job1/lease1 correctly retained.

Fresh fullcache-fit-i10-v2 changes only lease command to add the explicit flag;
source and frozen driver unchanged. Launch manifest8473dfb71ea5d6abf24a3549e2d93af1ab3ea3d430617275d2a7b949aad68749,
jobPID800085, runmtp-serve-run-20261204-105846. All four full original caches
allocated/touched with split13/25/37, slots6656/6144/6144/5632, payload56177459200B.
Persistent borrowed PP resources initialized/parked. First owner initial full
readback passed6656slots/14326169600B. This is only an intermediate witness.
Owner1 PP-parked free: HIP253755392B, sysfs174198784B, before native obligations.

Physical accounting caveat: closed_old_caches sysfs did not reflect release of
old cache BOs before the next allocation, although the logical cache was closed.
The strict net-VRAM-delta test can therefore be HBM_UNCONFIRMED. Do not weaken it
or equate readback to physical residency; inspect actual per-process/BO accounting.
At this checkpoint SSH dropped during a read-only accounting investigation.
The detached bounded lease owns the experiment and restore. No second run may
start until its fate, boot/processes/KFD/lease and actual I10 production are checked.


### Full-original UD fit: reboot v2, completed construction v3, physical discriminator v4

v2 (run105846) interrupted by host reboot after initial full expert readback and all18 graph captures, before final post-capture readback. Original job/lease exits unavailable; no fabricated exit receipts. Boot after reboot cff06aea-3ff4-4c4f-bb04-b6177944335e. Saved journal has no proved root cause; pstore empty. A simultaneous read-only DRM debugfs/fdinfo investigation hung, so it is a confounder, not a proved cause. Do not read amdgpu_vm_info concurrently with GPU construction. Auto recovery preserved intentionally-stopped workload state; normal GPU-lock-guarded stratactl start restored selected I10, recovery exit0, actual7a1b/healthy/auth401+smoke. Recovery protections unchanged.

v2 interrupted archive818808B/71files SHA9440a1267fe8a4680b4323ec2957969b1493ce3065d835a4752d56bc9bbc74c9, all bytes copied/verified on nc-lab; original272NUL engine-log tail retained. Recovery scriptSHA007b82a7c2673e7a4e4d863bd7bbffd7eb1a4035f8fa044ce856dfea08351832.

v3 (run111228) changes only durable marker/phase receipts; no external observer. Same90a5b016 native ELF, native exit0/wall153.894125219s (startup only, excluded performance). All24576 expert slots/56177459200B verified both initially and after captures;18 real graph frames,4 positive mixer-stack graphs W1/W2; six senior+three child and MTP constructed. Final HIP free bytes per owner: [922746880,111149056,1203765248,1107296256]. No PP execution/GEN/lazy-workspace/serving admission or speed claim.

v3 strict global accounting remains HBM_UNCONFIRMED: original closed-cache sysfs snapshot still includes old retained BOs, so net growth is smaller than replacement payload. Driver job1/lease1 correctly retained, native itself0; I10 restored with actual7a1b/authenticated smoke. Archive818764B/70files SHA554c08c556f9aa252b221cacb346d046a82c6c8ec247b22004c1d5737a924be5, all per-file hashes verified on nc-lab.

v4 does not weaken or rewrite that netdelta result. It adds a bounded sudo helper reading only the actual engine's four DRM proc fdinfo descriptors at the final drained FIT_ACK barrier. PID/startticks/boot/actualELF and PCI owner identities bound; two stable samples; require total=requested=resident VRAM, zero evicted VRAM, enough bytes for known unchanged cache, physical global counters consistent. No debugfs, no concurrent GPU work. Actual I10 fdinfo schema read successfully (8 records, roughly75–111us each); decoder22 negative cases rejected plus two synthetic positives/duplicate-alias dedup. These are host tests, not yet v4 GPU proof. Launch tar788506B SHAab9eb4fc67ad83c85ec0b936dbe42248b1b559d689b8edaa119377d2b9ccba54; launch manifest7e24759a95d348665b07a8dd1d907107f9fe7ad6126da88f0e67620837c1d90b; driver99895487e5bd13f283ad7b5ec1c436b43c64432713f101ed02a1dd62c9042e6e; fdinfo helperabf475681c9b80d70ee8cfa9870d3872a58872232af2f3cb9159ab5dac623bff. Quiescent construction residency, if proven, is not steady execution qualification.


### v4 actual construction residency — root-validated, production I10 restored

Run mtp-serve-run-20261204-112744, native/job/lease0, unchanged90a5b016 ELF/source, no reboot. Independent final drained fdinfo snapshots agree: resident/requested/total VRAM bytes per process [16156495872,16966295552,15865126912,15972564992], evicted0 each; physical free [911814656,81039360,1173913600,1074769920]B. Known fixed hipMalloc cache payloads [14326169600,14994636800,13932953600,12923699200]B plus two all-slot byte audits and18 captures. This proves construction residency at the paused boundary, not steady PP/decode, per-BO GPUVA mapping, production admission, lazy execution workspace or latency. Original global-delta diagnostic HBM_UNCONFIRMED retained verbatim.

Archived826810B/75files SHA31c9c5b112de82d635b54aa7069ebbd599ed1d102d3224f31e665eaa8159e8be. Root copied and verified every file, reran native capture/byte parser and independent fdinfo evaluator against raw receipts. Saved fullcache-fit-i10-v4-root-analysis.json. I10 selected unchanged and restored with actual7a1b/healthy/authenticated smoke.

Source-only alternative split13/24/36 is unattractive: moves L24=1162MiB experts owner1→owner2 and L36=1062MiB owner2→owner3; accounting delta free approximately [0,+1269.411,-116.744,-1152.666]MiB including dense/HC/adapter/repeated state/trials/verifier/mixer differences. This likely overfills owner3; not a hardware result and not launched. Current positive construction uses13/25/37, KVresident20480, logical393216, original experts/HC194/slider FP32, old reserves1600/2300 parameters and separate diagnostic admission.

### Borrowed prefill: actual GPU lifetime qualification on I10

Experimental source remains separate from production. Base I10 6af4178b,
split10/23/36, KVresident32768, logical393216, T2/MTPW2. Diagnostic mode1 owns
PP4096; mode3 borrows request-bounded storage from the same permanently masked
cold expert tails. Both arms use exactly the same visible experts and numerical
dispatch. No refill, full-residency or speed claim follows from this comparison.

Initial cap1 gates passed actual PP/MTP with owned4096 versus borrowed4096
(screen-v1, archive155528B SHA7dc293229cd889a54a982a1e5e9005d45f4e2e39584b7e0a6d972e0a31db8aa9)
and then request-bounded chunk32/end32 followed by chunk141/end173
(screen-v2,155550B SHAda164e99622f319951cdd8036cf2ab1656c85d59fcaac6e5111e2560d145af94).
Tokens and all8owner+2tail state records matched in each gate. These cap1
screens exercised prompt/MTP but not sustained native decode.

Expanded state-v1 failed during ordinary startup secondary expert cache fill,
before READY, PP_LOAN_MASK or GEN. GPU08:00 reported XDMA permission/page faults;
root cause remains unproved. Existing fill_slot_blocking already uses pinned
staging. No reboot; lease restored I10 actual7a1b, healthy/authenticated.
Failure archive98994B/46files SHA6256b3051d651573666dd23cee4ac886b9e97a12e49496dccc805cd24cf53155
preserves kernel evidence. One fresh retry did not reproduce this startup fault.

Expanded state-v2: control completed16 requests; bounded candidate completed
6144-row PP but park refused "host prefill work is not drained". Source root
cause was the persistent idle HandWorker pointer, not proved outstanding work.
Original idle checks deliberately remain. New drain_loop_loan_host requires
returned read/pipeline/outer futures and consumed MTP final_rows, rejects
active/control/failed/callback/self-thread states, explicitly joins/retires the
worker and finishes the stager. Caller then fences all four GPUs before park.
It does not infer scheduler quiescence solely from the local gate.
Failure archive184113B/60files SHAcdd75fa7c55faaff1c8aae649bd987968db0825a9f5264295f1b22ef682cfd86.

Frozen PP-v2 source manifest535e33b07717ffbf0ea126ef9fb2afb0c6f1228f4150162f6ac24408e733bcaa,
full I10 patch6b644b5ba7af8ef1705db1f7ce366913fda54ffbcc779ea7780c45b378778f07,
incremental drain930f47cbb103ed5ac0f08a68d965f6f078d24a3671e4422ad51c4081c69066db.
Extracted actual HandWorker/method host tests plain and ASan/UBSan passed
14 rejections,18 completed joins and a concurrent active-visit case per mode;
GPU/Stager mocked. Native noGPU-constrained build99.100785669s/0,
ELFc6d0882d04c14fafd6a4e3cb2ba6fd9a78a6bc0942859ec8427beca6e149a6d2,
kernel6a14 unchanged, source receiptae8782280ddf559012e18477c4729863abb9d836365e6ca03320040802c02da3.

State-v3/run121839 completed job0/lease0. Both arms16 requests:6144PP, C04 and
instruction/JSON fixtures, actual native W1/W2, cache live append32/remount,
equal-prefix zero-read, real STOP during native TG and post-cancel reuse.
All15 noncancel output/protocol/MTP signatures exact. All60 owner and15 tail
state records exact, including every PLE and active KV field, no exceptions.
C04 actual266 wide windows; each forced W1 fixture one W1/no wide.
All60 candidate host drain markers passed, retired_worker1 only on >4096 PP.
Canaries and all unmasked expert bytes readback passed. STOP bounded16..24 and
correct prefix, cancellation token count intentionally not compared as exact.

Archive212742B/64files SHA1e6d32421fbe3b0cff6be54eb2f553cdd132ef69242e0864adc8147195d8b684.
Root independently verified every archived file and replayed rows, capture
coverage, canonical state and runtime/drain evidence against raw logs.
Root analysis15ced372cb7a0a4f7366f2ddf7402d42c9b48116a93887ba0ded91e4da802cc1.
I10 actual7a1b/healthy restored. This is a storage/lifetime correctness gate;
global fences/readback make timings diagnostic. No AgentOps, production,
refill-safe execution or full-residency qualification yet. STOP during PP
remains a separate untested gate.

### NC workspace recovery and next full-cache phase experiment

An external operation removed the old nested nc-lab checkout and artifact
directory while the independently leased MI50 experiment continued. Neither
root nor the source reviewer deleted that checkout; cause/owner unconfirmed.
MI50 source/build/run/receipt archives survived intact. A new clean GCNStrata
clone existed at main1c18fd16. Work continues in isolated worktree
/home/opencode/ai/GCNStrata-ud-loopfast-20261204, branch
rnd/ud-loopfast-resume-20261204. New artifact root:
/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203.
Do not modify another agent's clean checkout.

Frozen PP-v2 was recovered from its remote source archive22268B
SHA26fbb524f2e67970dfe868cb1d25ebdd42173315c0df21bef779db0efebdab4a;
all9 candidate files reconstructed from canonical I10 and verified to exact
manifest SHA. Original split13/25/37 patch reconstructed with exact original
d9e6c30e98482462a3b645d07c2bb782c86d69e2b6cfc96d8ae35b379760bc57.
Fullcache startup source archive772287B
SHA8f6294da53775c3f58567eaa0a17c9d5b39140d62d2aee3ff68b036f974f581d
also recovered. All66 remote receipt archives42574837B were recovered and SHA256-verified;
there is no reason to repeat completed GPU measurements due to the NC loss.

Next controller composes those qualified components behind a separate default-off
lab flag: final original24576-slot cache before captures; all-owner tail masking
before scratch writes; persistent PP bind/consume/drain/park; immutable-source
refill and byte readback; publish full maps; then native decode. It preserves
ALL_RESIDENT=0 and existing credit/commit protocol. First cheap discriminator
uses serial PP with paired four-credit storage and <=4096 new rows/request,
split13/25/37/KVresident20480/logical393216. This narrow mode is explicitly not
a throughput or full-context qualification. Construction-only fit is proven at
one boundary; lazy execution allocations and the tight owner1 ~77MiB physical
headroom remain real risks to test. Source review/host tests precede native build.
Production remains qualified I10 until actual correctness, quality and E2E gates.

### Full-cache phase v1: first PP/refill resident, odd-row guard defect isolated

Composed source manifest8654137347581b21d585cea98e84c1031c4e74d69151672cb0df799d7ebe5113,
full canonical-I10 patch15ea5ee6584ee1aa3f1e65aafc8e634f3c08ac434ed4faece48c9461816f4930.
Host/source review passed; source archive527763B
SHAc7eb5eca49e852ba8fb27b3924d5dd430ccbe80f27342ea298a6022c46f2c1e1.
Native build89.311738s/0, ELFfaab2fc6cb00b0849d89f1b320588d013cd0128cdc7f8aaa23446b977e9df525,
kernel6a14 identical, source receipt6ca411ea6abeef76d28bb23dd42383b8ccbf50150b120d9489b3c49bf73037f2.

Seven-request screen-v1/run124000 reached READY after all24576 original blobs
were verified before and after18 captures. Actual PP32 completed, MTP consumed
its rows, all owners drained/parked,1227955200B of original expert payload
restored/read back and full device maps republished. First cap1 DONE succeeded.
Root verified quiescent fdinfo at READY and this DONE: total=requested=resident,
evicted0 on all four GPUs. After PP32 process VRAM bytes
[16165462016,16971300864,15869550592,15978762240]; physical free
[902848512,76034048,1169489920,1068572672]B. This proves the first prompt/refill
transition with original weights physically resident, not native TG or sustained fit.

Next append141/end173 failed BEFORE masking/writing: whole_tail_loan incorrectly
required loop length multiple256. Actual LoopBorrowLayout includes16*tile bytes
at its end, making rows141 size modulo256=208. Arena and main/LoopRows start
addresses remain256-aligned; the exact storage length is only4-aligned. Root
and independent source reviewer reached the same cause. No observed OOM or
weight damage. First32/4096 host cases happened to satisfy the wrong predicate;
new regression must cover actual141/173/241/405 layouts, not padded substitutes.
Narrow fix preserves raw active length, exact loop_loan_bytes equality, whole-slot
masking, all bounds and canaries; validates4-byte length alignment while retaining
256-byte start/main/slot alignment. Frozen v1 is retained.

Screen failure archive129726B/47files
SHAaaf38a478c52c054caa0b7d38e4f6de4885f03b665049a8ab1c769c3bfad6195.
Root verified every file and independently reevaluated both raw fdinfo snapshots.
job1/lease1 retained; I10 actual7a1b/healthy/authenticated restored. No speed,
quality, W1/W2 execution, STOP or production admission claim. A repaired source
will repeat the same frozen seven inputs before any broader test.


### Full-cache phase v2: original UD executes PP and native W1/W2 with all experts resident

The isolated length-alignment fix changes only the required LoopRows length
multiple from256 to4; start/main/slot alignment remains256. Host tests
148730 assertions per plain/ASan/UBSan mode,96 actual layouts and explicit
old-header regression passed. Source manifesta190e21afcab214557f06c8253c8ecf7f64646921de4e5170151e14234c5395e,
full patch2e29b767249c91abfafd632288fa048ec7a267deb114889d157a4353a2116a1a.
Native ELFef87abccd6e8e6996c2a322436e3ac8720aef1f54b064da0e0417e2707bf2a73,
kernel6a14 unchanged.

Screen-v2/run125006 passed all7 frozen requests, job0/lease0:
cold32 -> retained append141 -> appended68/native64, then two identical
cold W1/I01 and W2/C04 pairs. All24576 original expert blobs,56177459200B,
were verified before/after18 graph captures;8 startup/request refill rounds
completed. Both cold pairs matched tokens, MTP acceptance and all canonical
owner/tail state fields. Actual native callback witnesses counted320 W1 calls
(3200 routed entries) and6912 W2 calls(138240 entries), misses0. These count
senior plus speculative-child callbacks, not distinct committed tokens.
All8 READY/DONE fdinfo snapshots showed requested=total=resident, evicted0.
Peak sampled process VRAM bytes[16171397120,17008095232,15906357248,15990579200];
minimum physical free[896913408,39239680,1132683264,1056755712]B.
Owner1 has only37.42MiB physical headroom after short lazy execution.

Receipt139372B/49files
SHAc13b2215da92d94d184d7088c4767f6e4f012bbc3de9cba3676599cfb1ecd67f.
Root independently verified every file, raw protocol, all state fields,
phase evidence and raw fdinfo; analysis79eae2efae24d4401b7706a4ff3a13ded8af53ce304c21216c599c6c449a9731.
I10 actual7a1b/healthy/authenticated restored. This is short native execution
with diagnostic policy_admission0, not ordinary production admission,
AgentOps, sustained/full-context qualification or a speed result.

### Next discriminator: original full cache + existing PP4 + PP STOP/reuse

Controller-v3 mode2 restores existing run_credits4 for >4096 new rows;
mode1 retains the qualified short serial path. Paired storage was already4;
no arithmetic, native graph or commit changes. Source
cff656f35b718706e8a8db267a17aa61db56c59fa0d2517b752dbcfafb4d9935,
full patch3c7bc96e233a67fb1f101a7ee83170b6b20945d30c15b9f1fd389a014ce68de7.
NoGPU build85.146721s/0, ELF824d9df1ba962eb78824dd3234c186ff07f9cd6e29e7b951c48f0e87190a8970,
source receiptc694847bb4d62680bcde8527c568ea972d2e31e0cf473da66eb95a16e4ede261.
PP4 gate:6144 cold/STOP after observed PP4096/postcancel cold, W1 repeat,
6112+32 live append, detour and equal-prefix remount. STOP read_n is actual
committed PP progress, distinct from requested rows used for loan/worker sizing.

Actual GGML headers at3cf03257f219afbe7334045ff7c6a06ac68c627d show all66
UD/gfx906 MMQ configs stream_k=false: additional pool workspace T32->4096
is0B. Large GU/H/Dm/Xq/Hq buffers already belong to the loan. The selected
platform/hip_compat/cublas_v2.h cublasSetWorkspace is a no-op, so internal
hipBLAS workspace and lazy modules remain the real unbounded allocation
question. Actual image exposes public hipblasSetWorkspace. If large PP fails,
a narrow PP-Gemm-only real workspace binding is a discriminator, not an
already-qualified fix. No unsafe hipblas-to-rocblas handle casting.
Support:fullcache-phase-controller-i10-v1-support/pp-lazy-allocations.md.


### Full-cache PP4 / PP STOP / reuse qualification

Fullcache-phase-i10-pp4-v1/run131500 passed job0/lease0, eight frozen requests.
Original UD bytes, split13/25/37, KVresident20480, logical393216, PP4 and native
W1/W2 were unchanged. First cold6144 completed; real STOP sent after PP4096
left read_n4096, zero output tokens, zero native calls, accepted/offered0.
All workers drained, tail canaries passed, original payload refilled before
canceled DONE. Cancellation latency7325.456ms includes in-flight PP plus serial
diagnostic fill/readback; it is not an isolated cancellation-kernel time.
Postcancel6144 and cold-I01 repeats matched complete output/MTP/state.

Retained6112+append32 and detour/equal-prefix remount6144 matched outputs,
MTP and all active owner/tail state. Before freeze source+existing receipts
proved one explicit metadata difference: only foreign owners1..3 ple_prev
must be -1,-1 on live path and248069,271 after snapshot restore. These owners
do not contain physical PLE layer1. All other fields, owner0 PLE, ple_token,
extra LOOP slots, KV/GDN/QSA and MTP were strict. Raw metadata was retained;
this is not a blanket exception or cross-arm parity relaxation.
Thirteen positive/twenty rejecting host harness checks passed.

Nine raw quiescent fdinfo snapshots: requested=total=resident, evicted0.
Peak sampled process VRAM[16167686144,17008873472,15907106816,16023339008]B;
minimum physical free[900624384,38461440,1131933696,1023995904]B.
All24576 experts audited before/after18 captures and across8 refill rounds;
actual callback totals128 W1/1280entries and2048 W2/40960entries, misses0.
Twenty-eight owner/seven tail fingerprints retained.
Archive145390B/48files
SHA87fd64554f5af3176ee26fa13bf86d9485b3f6a92a0c6866c70af38dbf90f1dc.
Root independently verified allfiles, raw native protocol including actual
partial STOP, phases, state and raw fdinfo. Reproducible verifier:
fullcache-phase-i10-pp4-v1-root-verify.py; root analysis
4c0bd6a5c8e1f4071a95c9036dc792d8362d28e33e7e78ffc53d5e65f42a74b1.
I10 actual7a1b/healthy/authenticated restored. Still no sustained256K,
AgentOps, speed or production-admission claim for the full-cache candidate.

### Refill, not a dense-scratch-only rewrite, is the next discriminator

Source calculator reproduces all7 previous short-screen epochs and28 owner
main/LoopRows/whole-slot refill records byte-for-byte. PP32/end32 main
301603072B/owner and totalrefill1227955200B; append141/end173 main332415488B
andrefill1401113600B. Computed append405/end6144 main432550912B and
refill1933414400B has NOT been run on hardware. Fixed floor includes dense
dequant64MiB, nominal BLAS32MiB, FP16 expert18.75MiB, gather43.75MiB and
staging87.5MiB. Existing GDN/QSA/MoE buffers already alias via max.

Owner1 LoopRows alone:32=9191936B,141=40501968B,405=116335440B.
Even optimistically removing every fixed weight/workspace array and planner
slack leaves44110336B for current cold32 bindings, above observed free39239680B
in short screen. At256K, current whole-prefix KV staging for append32 is
about264MiB; selected-row stage is only available atT<=8. This is a bound
for this layout, not proof that every alternative algorithm is impossible.
Dense N-tiling alone cannot eliminate refill here; do not build it on that
false premise. Support short-prefill-memory.md SHA014177b49c0c3d36d5159daa75df5ac0929fff2346593740485cc827bf7e315e.

Next default-off experiment separates serial vs four-owner parallel refill
with identical payload readback, then disables hot readback separately while
retaining full startup/final audits. Review found that actual GGUF
blob_stable returns globally recycled unpinned stage storage: concurrent
owners must use private copy_blob buffers, not retain those shared pointers.
Every hot mode uses the same private source-copy path for a fair concurrency
comparison. All launched owners must join even on source/copy/verify/launch
failure before any full-map publication. Hardware result follows below.


Refill-v4 source frozen at42388dc1f11aef98c1e22745627efae2a6d2ac5b519eb925b4d56c7e3b72b431,
full patch90d7a9b05a9d4cb631d8dfcc5d22743f9399a0c66e415e9306bf09f1abff1c7f.
Actual extracted audit/refill host tests:9 positive/25negative per plain and
ASan/UBSan mode; private source-copy lifetime and all-owner joins checked.
Source archive514891B SHA f1dcdcc9ac1e193e264490af3534f176a0863d90735f65beb37162d58ab79e1e.
NoGPU build84.783794s/0, ELF5fc87eff2386928e3987ab8aa2e0ca1ce7a72fa716340896ef85f34ef4786210,
source receiptf9071d4b05518750b94dc46b1387164bc190f8ba2d84ff2268404de8fec38433,
kernel6a14 unchanged. Completed lease fullcache-refill-i10-state-v1/PID92833
on bootcff06aea-3ff4-4c4f-bb04-b6177944335e; source, logs and inputs retained onMI50.
Three arms S0/P1/F2 each replay the same8 PP4/STOP/reuse requests and require
exact noncancel tokens/MTP/all canonical fields against the previousv3 gate.
Frozen input archive91921B SHA7092ebc1e537e952062aa959eb5d100d7aeece1decf7d1c825ff49b307574f09,
manifest a418c7ff4ab63a03ae057d3c209b513a879959c395d0b6a5c3df37812c45546e.
Run133514 completed job0/lease0; production I10 was restored and authenticated
smoke passed. All24 requests passed: each arm has28 owner/7tail canonical state
records,9 physical-residency snapshots, real PP STOP at4096 and successful
postcancel/cache/reuse. Every noncancel token/MTP/state field is exact across
v3 and all three modes. Canonical state SHA3766fe8016303ca72b9bab9b31b83077b757d906800be8993c564c743e2134cb.
Initial/postcapture full original payload audits passed; P1/F2 also verified all
24576 original expert blobs at explicit QUIT after all requests.

Measured host-wall refill subphase for9,420,544,000B, mean of four events:
S0 serial+readback5298.805ms; P1 parallel+readback5167.343ms;
F2 parallel/no-hot-readback2597.751ms. For append32 refill1,253,888,000B:
700.638 /688.349 /347.685ms. This is not an ABBA E2E performance result.
Parallel ownership alone barely helped. Source and blocking default-stream
copy calls inflate under concurrency; inspect explicit-stream/batched DMA
before treating four host threads as four independent transfers.

All76 receipt files verified and raw protocol/state/fdinfo independently
replayed by fullcache-refill-i10-state-v1-root-verify.py.
Archive258056B SHA0cb82958e4696a08517a317d3f5b7db3c2f70faf35ab1c50c87ece635b419ab3;
root analysis9d8ede9bccd850b433c4c8a527c1ba85c87401c7fda0ae3c7b14f336f4e655bc.

The diagnostic state hash adds roughly4s outside native PP/TG timers at6K
read0 remount; its resident consistency check alone performs at least76172
blocking copies. Next cheap discriminator reuses this ELF with HASH0, retaining
all phase fences/maps/canaries, F2 and startup/final audits. Compare production
geometry, matched partial geometry, and full residency in reverse order too.
No full-context, AgentOps, sustained fit or production-admission claim yet.
Legacy reserve admission is still bypassed: the audit describes an explicit
specialized future-allocation policy, not relabeling policy_admission0 as1.
Support fullcache-admission-review.md SHA5092aabfe328a63621cbede81ed95950a5d6a8e7adaa25ac0e2de2f11cefb4c3.

Completed bounded clean screen fullcache-clean-i10-screen-v1/PID101520/run135236, same boot; job0/lease0, I10 restored and authenticated.
Three arms O/M/F each11 requests, HASH0. O is actual I10 production ELF and
geometry; M is v4 off with split13,25,37/KV20480/ordinary partial admission;
F is that v4 with full-phase/refill2. This first screen is not order-repeated;
only promising candidates justify reversed performance/AgentOps/long-context gates.
Frozen input archive86399B SHA fdd5fedf3cb54355128157690f3c36c9c07f68a437e894be044c08ebdba73426,
manifest af3562f3c0f24ecade02b1137cea4d526786f5e1d4a6e4894b78a608db6722ba.
Raw protocol records GEN/READY/RESUME/REUSED/T/DONE/QUIT with monotonic times;
host validator passed prior-I10 replay plus12 rejection mutations.
Potential refill serialization root cause: std::async inherits main CPU0.
Existing StageThreads helper explicitly widens affinity for other copy jobs,
but this v4 refill does not. Per-thread hardware affinity was not sampled in
v4; test unchanged blocking copies with explicit auxiliary CPU affinity first.

### Clean original-full-cache screen and refill-affinity discriminator

O/M/F11 requests each passed raw protocol gates (33 total), HASH0. Control O
is actual I10; M is v4 ordinary partial cache with matched split13,25,37/KV20480;
F is v4 full-phase2/refill2. This is one order, not ABBA. All C04 candidates
still pass41/43 frozen semantic checks (empty/whitespace failures), so no
correct-task speed gain follows from their shorter output or wall time.
C04 native TG: O493tokens/10699.5ms=46.077t/s; M459/9525.1=48.188;
F479/9266.9=51.689. Different numerical expert paths and output trajectories
prevent an exact optimization claim. The16-token I06 output was identical:
live32 wall O1537.045/M1442.085/F1469.337ms; TTFT1138.465/1074.086/1168.456.
Equal requested append size does not make unrelated cache histories comparable.
Cold I06 wall O17318.319/M17143.342/F20532.070ms: refill dominates the full-cache
regression. Remaining PP overhead after refill is not causally attributed.

Full arm12 quiescent fdinfo boundaries: requested=resident=total, evicted0;
physical free minima[900644864,38440960,1131945984,1023991808]B. Full native
route witnesses have zero misses, including startup/postcapture/final original
payload audit. During PP, borrowed expert tails are absent by design. No
256K, sustained TG, real AgentOps or production-admission qualification yet.
Archive238656B/72files SHA
b3a7aaccc2dd87bad99a4f94c6f56b435738c2229590ccbb6c641e5caf74746d.
Root replay analysis b5feba99de85d65a30a25ea5a86da2c7045c0070d661eb87152dc4c46889e3db;
frozen C04 checker bdb479e96dd3486956bac16ecc649692f438fd15791ee31601926b8460952cb1.

The next cheap micro isolated inherited host CPU affinity, before changing
DMA API or batching. Four independent owner jobs use unchanged blocking
copies and synthetic data with the exact9,420,544,000B/4094-blob refill shape.
One warmup and two timed iterations per fresh process, order inherited/aux/
aux/inherited. Main is pinned CPU0 after HIP init; aux owners use16/17/18/19.
Means3297.596ms vs1158.073ms (-64.881%,2.847x). This is a synthetic copy
component, not model speed, measured PCIe bandwidth or complete historical
byte retention: every byte of the final128MiB/card ring and canaries passed;
earlier overwritten transfers are not retained. All process exits and raw
validators pass. All46 receipt files independently hashed and replayed.
Archive42456B SHA6b31b4991c7c0991a49138b902d18d68f236a808f04bbb81400f85676485e7cc.
Micro ELF d19d744965a3e535129ea05a8860d8dbc4e25da98a09e2f086456f90fbee1aed.
Actual compiler isHIP7.14.60850/AMDclang23.0.0git in the pinned build image;
HIP6.4 documentation was API background, not the installed version.

v5 isolates serving placement with default-off STRATA_UD_FULLCACHE_REFILL_AUX.
It uses public place_off_host()/pin_current_thread() and the configured aux
plan, with exact actual-mask checks before each owner's source/copy work.
No hardcoded lab CPU IDs, new copy streams or changes to bytes/graphs/maps/
fences/private source lifetime. Parent plan and all-owner joins fail closed.
Source manifest36266cfcf7609ccabe3db37f29925612f4a5e897620fd1c8ffc7e4c6ae307d1a;
full patch9789a17d9461941e6ec4c0c0b6ca0c45cfd41e5a4c21f8676838c43f6756982f.
Host and serving state gates completed below; ordinary ABBA/AgentOps/full-context
qualification remains pending. Production remains I10.

### v5 serving affinity: exact state gate PASS, ordinary ABBA active

Only start.inc changed relative to v4. Independent verbatim-extracted preflight/
refill tests:94 cases per plain and ASan/UBSan (17positive/77negative), including
per-owner before/off-host/after/mismatch/disabled failures, zero source/GPU work
before failed placement, parent-plan changes before launch, partial launches and
all-owner joins before any publication. Source28-file archive525147B
SHA066d6d8d5a34ae73373323dc7bdf696c5fbfe83155a31b1de03cda85815d75b1.
Host receipt1681971231704c8e927389a442c08e21eb38314e12d36de8d1b964cd547687b7.
NoGPU build84.689799s/0; ELFf925754008c594131d442c4df81505cd4c77e8b10c261f0ce3dc6b27ccacf5c9,
source receiptc78547d9282c955174eb1152b01510d2f0bea72ab3570ae8c5f3ba007a63ac62.
Kernel6a14 and numerical/protocol sources unchanged.

Completed fullcache-affinity-i10-state-v1/run142118, job0/lease0, I10 restored
with authenticated smoke. Same v5 ELF, phase2/refill2, only aux0/1. All16 frozen
PP4/STOP/reuse requests passed. Each arm28owner/7tail state records are exact
against prior v3/v4; canonical SHA3766fe8016303ca72b9bab9b31b83077b757d906800be8993c564c743e2134cb.
Both real PP STOPs committed4096, no native output; postcancel/live32/equal
remount passed. Original full payload passed startup/postcapture/final QUIT
audits; nine quiescent physical-residency snapshots per arm passed.
All28 candidate workers recorded before=CPU0 and after=configured16..31,
matching the captured plan before any source/GPU copy.

Measured diagnostic host-wall refill mean(four9,420,544,000B events):
aux0=2616.857985ms; aux1=941.875547ms. Append32/1,253,888,000B:
346.879972→114.536058ms. This identifies a scheduling flaw introduced by the
v4 parallel-refill prototype, not a newly discovered I10 production bottleneck.
It is not yet an ordinary E2E/AgentOps speed claim.
Receipt204532B/66files SHA6825fb32912c7ab3a9f9149d4eea1937b51f9fe053ba0521e01ff0bb48b3b0d0;
root verifier fullcache-affinity-i10-state-v1-root-verify.py rehashed every file
and replayed raw native protocol, state, phases, actual affinity and fdinfo.
Root analysis27f65e6097e863c851ae12c4c1dab7b473669dc1ec6b50383285a605e3b5beb0.

Completed bounded fullcache-affinity-i10-abba-v1/PID125883/run143133, same bootcff06aea; job0/lease0, I10 restored/authenticated.
F0/F1/F1/F0,11 ordinary requests per arm,HASH0. Only affinity changes.
Requires exact tokens/MTP/resume/read counts against historical v4 full arm
and repeats; retains phase/payload/final audit and physical memory checks.
Frozen archive89394B SHAa419402d68936b905f2ef0b0bec812a8db339d3359187a08a5eddc6f1a6ec646;
manifest7d332d976361934cb8c35744bf3324506349ca17390a3a36b84f3e3592c1365c.
Real AgentOps O/F harness and26-request10K/64K/128K/256K gate are being prepared
on NC; neither has run. Full-cache production admission remains unresolved.

Independent KV/hipBLAS accounting is saved in support/kv-residency-headroom-i10-v1.
Existing CLI16384 frees0B because of allocator20480 clamp. A separately qualified
4160-page-slot window could save19.42749MiB/central owner while preserving T8
predicate, logical context and authoritative INT8 bytes; no GPU test yet.
Public hipblasSetWorkspace exists in actual headers, but current selected shim
is no-op; library private workspace savings remain unknown, not assumed32MiB.

### v5 ordinary affinity ABBA PASS; real O/F AgentOps running

All44 F0/F1/F1/F0 requests passed. Outputs, MTP, resume and actual read counts
are exact across all arms and against prior v4 full-cache screen. Only aux
placement changes in this ABBA. Means inms, F0→F1:
live32 TTFT1167.739→938.466(-19.634%), wall1468.849→1238.990(-15.649%);
restored32 TTFT1355.044→1119.877(-17.355%), wall1655.941→1420.116(-14.241%);
cold6144 TTFT20229.880→18511.269(-8.495%), wall20530.435→18811.225(-8.374%).
C04 has identical479tokens/MTP222/256: PP2716.1→2425.4(-10.703%),
TG9226.9→9219.0(-0.086%, no decode-kernel speed claim), wall11944.080→11645.512.
The same C04 output remains41/43; this is not a correct coding task KPI.
Each arm has12 quiescent physical-residency snapshots, zero evicted VRAM.
Tight-owner physical free minimum remains about38.44MB, not a new reserve.

Receipt318499B/87files SHA51902a08204929011bbe51b768d5303801d1b8df5b262fa48ca0a60b16f94114.
Root fullcache-affinity-i10-abba-v1-root-verify.py rehashed allfiles and replayed
raw protocol, masks, full payload audits and raw physical records; analysis
0cf805dc6612a1c56476dcf5979ee9f5caa4ecc906e922d0267193a67a1dceb7.

Active fullcache-affinity-i10-agentops-v1/PID134840, bootcff06aea.
O=actual I10;F=v5 fullcache/aux1; same canonical I10 server/frontend, plain
reasoning literals and naturalDONE. Three unchanged frozen actual checkout/
tools/patch/tests tasks, one O/F pair, numerical trajectories allowed.
Lab-only _parse_done logger and explicit QUIT+300s grace preserve generation;
full final payload audit is mandatory. Native/source/API/frozen fixtures and
30 meaningful host gates passed before launch. Source39455B
SHAbba6fc1c093350c02b8a8082c38fae7b70fca111cc101e18e0019956813e3fc9;
manifest9669780e1a084cc38db77f97952b7214ef03384ed8bb51db8935fe2b92ad10ea.
No AgentOps quality/speed result yet. Full256K gate is prepared but not run;
it will keep original26requests/10JSON oracles and actual raw protocol/memory
evidence. Production admission and long-lived-session headroom remain open.

### Full-cache AgentOps v1 infrastructure failure; v2 real tasks active

V1/run144835 completed job1/lease1 before either model arm was started:
preflight constructed dict(**pin,status=...) while pin already contained status.
This is a harness TypeError, not a model quality or speed result. I10 restored,
actual ELF7a1b and authenticated smoke confirmed. Immutable negative receipt
47881B/43files SHA44c20662e4b28869b1d9938f4734e1b3ae7b23b589337360a2af49ff71cdd968;
root rehashed every file, verified no arm directories and the restore evidence.

V2 keeps driver/server/evidence/runtime/lease bytes unchanged, fixes the dict
construction, checks pinned status and both restore receipt hashes, and runs
actual prerequisite verification before invoking the lease. Host35PASS includes
both real archived prerequisite receipts and four status/hash mutations; root
and independent reviewer reran it. Actual MI50 prerequisite validation passed
before stopping production. Frozen manifest
ae001489d6eb9615eebbac793a70f0c0d22ad70d07120f452d58e1cb7b10b5da;
source40195B SHA5562cf527384ac6b47b256a3eaefd06847e2a108e4ae1ec56cc8e93181605ab1.
Active fullcache-affinity-i10-agentops-v2/PID141115/run145832.
First production O arm reached READY and real tool execution. No result yet.

KV-capacity component is prepared on NC only:
support/kv-cache-cap-component-v1, archive34523B
SHA73ff44bc2cf4496cf005b0387037c3a8b7ae3de34a3725ace9d04239640c1761;
manifest510db4e6d40d47aaee35defda15427760c0f9e2f91d05c9ca4f041b7abc8cc0b.
Extends existing kv_window_parity optional CLI, numerical kernels/runtime floor
unchanged. Planned5120/4160/2048slots, direct+graph, W1/W2 eviction and T8 exact
existing fallback predicate; full byte/attention memcmp, poisoned outputs,
inverse maps, canaries, overflow0. Host plain+ASan/UBSan150legal/15reject/
252actual-predicate comparisons passed; real HIP/GPU NOT_RUN.
Requested5120->2048 delta is62.16797MiB per central owner, not observed physical
free. T4-8 would use full KV staging; no effective-context or speed claim.
The prepared26-request full256K gate now depends on actual V2 AgentOps PASS;
it remains unfrozen/unrun. Full-cache production admission remains open.

### Full-cache O/F v2: quality gate failed; path-normalization defect isolated

Completed fullcache-affinity-i10-agentops-v2/run145832, job1/lease1, actual
I10 ELF7a1b restored with health/authenticated smoke. Original frozen task
bundle, canonical I10 serving, naturalDONE/plain literals, max12turns:
O parser112.944926s, tokenizer140.783219s, runconfig150.244407s;3/3,
total403.972552s tests-pass. F parser110.934753s (-1.780%), tokenizer156.810505s
(+11.384%); runconfig exhausted12turns with0edits/0run_tests. F2/3.
No aggregate speed claim and no production promotion. Different trajectories
and final sources are numerical; all native/full payload/final QUIT audits
and three quiescent physical snapshots passed, native expert misses0.

Receipt3681701B/855files SHA8e47c5b51dc5db77cf392c0e88649bab2ef8ff25a24b97a153ce60c34681e586.
Root fullcache-affinity-i10-agentops-v2-root-verify.py replayed all raw hashes,
preflight/task/DONE/QUIT/full-cache physical evidence and source/tool traces;
analysis f46f79853861fe26eeb1b2623cf941072080b211d72751e0ec3b925e1172eed4.

Tool audit found list_files(".") returns[] while list_files("") lists root:
prefix matching treated "." literally. Both arms encountered it. F config
repeated empty path searches; O eventually used "". This is a concrete harness
defect, but does not prove it is the only cause of the failed candidate task.
Original v2 results remain immutable. No limits/oracles are relaxed.

New agentops-harness-pathfix-v1 adds only PurePosixPath normalization after
existing parent/backslash rejects, maps "." to empty prefix, keeps allowlist
and integrity guard. Root + independent review:7 path regression checks PASS;
SYSTEM/TOOLS/SCHEMAS, tasks/golden tests, sandbox, sampling and12-turn cap exact.
New harness149c0bd5caaa9a12be4c1583b042c3e78bcdf8e23f5402b3fd9dcf1185600c86;
manifest247350c45ca12e1f319951b69cc9acfec5ce9758637b7fde1473e49c3daa0dd2;
archive14857B SHA2044e91832408b5f9e309c04fae4a50f67d5426ea8b5d863b8aaf4c95f2c7cd3.
Original verified fixture bundle is reused read-only via a symlink.

Fresh symmetric fullcache-affinity-i10-agentops-v3, PID159049/run152646.
35host checks passed independently, actual remote prior gates/source/bundle
checked before lease. Manifesta12199e740e80756343fb6d89193ab3ec64cdff9840275de75ae1e7886125027;
source40460B SHA10483425608bcc1d8a9b2c04cad5babca5c45799ebc27785ac57dd2977d47c22.
Model O/F, driver/runtime/server/evidence unchanged. Both arms use corrected
harness; compare only within v3. Full256K gate remains unrun pending quality.

### KV capacity component: actual gfx906 strict PASS, runtime unchanged

Completed kv-cache-cap-i10-component-v1/run152101, job0/lease0, I10 restored,
actual7a1b/healthy/authenticated smoke. Built existing kv_window_parity with
optional component extension; ELFcef8fa9696316fe59dff91f51be9d8a4d641cfdf2f7bce06cbfe824ee52ca1f4,
unchanged kernel archive6a14e454. Build11.795s, source/build pinned.

Six GPU2 processes:5120/4160/2048 page slots × direct/graph. Actual width1/2/8,
far selection churn, repeat and changed K/V/Q, partial final pages, eviction,
NaN-poisoned outputs, byte oracle, map inverses and canaries:300 attention
cases/306full-byte audits PASS. All capacities and paths have exact output
hash98e1514d243d14cd and authoritative hash5deb624b2d58ef2c, overflow0.
Evictions14899/16818/16420;2048 safely uses full-stage fallback for bothT8 cases.
Total copied bytes84,560,256 /88,611,072 /162,590,208 in this synthetic sequence:
smaller cache is not automatically less PCIe work. Process timings are not
model/decode throughput. Seed40003/max40131 cells is not a256K context gate.
Runtime minimum20480 remains unchanged; requested savings62.168MiB per central
owner at2048 pages is a layout calculation, not measured engine headroom.

Frozen lease manifest4390320312403cae341e4c277a84cb90c79b6491891605ed17ed260430853b12;
receipt21085B/48files SHA f619d768662261061dcb227a5cf64f0650c7fafcf39144933774b600f10ed6b4.
Root kv-cache-cap-i10-component-v1-root-verify.py rehashed artifact and every
receipt, replayed six validators/cross-signatures and restore; analysis
1e00f067204f47cd129d8a44dbdf1868b90965de918c8409895d036f871f06ec.

### Next cheap discriminators after the active quality gate

QSA short-PP paired-query source study (support/qsa-shortpp-microbatch-v1,
manifest8abdda7e7a68d6be95b823673cbda888202bb6caff7f9e4d428b58b4f1e2b6bc):
keep append/indexer/GDN/GEMM unchanged, resolve2 then prompt-attend2 on one
stream. At256K removes264MiB full KV staging plus23.39MiB partial scratch,
but current PP32+LoopRows still280.97MiB. Combined with separate compact15
hypothesis paper floor50.82MiB; not measured fit. Cost+62kernels/QSAvisit for32,
+274for141, possible repeated-copy regression. Automatic merger changes at8;
new prompt-specific GPU parity is required. Existing KV component is not it.

Public hipblasSetWorkspace discriminator is being prepared NC-only. Selected
compat shim is currently a no-op; real private-workspace savings unknown.
No backend-handle cast, no production shim change, no invented32MiB savings.

### Path-fixed O/F v3: both3/3, full-cache slower; do not promote

Completed run152646/PID159049, job0/lease0, I10 restored actual7a1b,
healthy/authenticated smoke/401. Same path-fixed harness and unchanged fixture,
sampling,12-turn cap in both arms:
O parser110.861063s/tokenizer138.508486s/config91.020701s =340.390251s.
F parser109.503447s/tokenizer155.479448s/config116.142718s =381.125613s.
Both3/3, zero tool-argument errors. F/O1.119672529 (+11.967% wall); different
trajectories and source patches. Config O8turns/F9, tokenizer O6/F5.
V2 remains failed; fixing path normalization changes the harness baseline,
so old399/403s totals must not be combined with new340s as engine speedup.

Task totals O→F: PP136672.4→143875.4ms; TG197421.5→230311.0ms;
output9034→10885 tokens; MTP4029/4945→4838/6004.
More generated tokens and longer tokenizer PP outweigh the hardware path.
These totals are descriptive, not same-trajectory kernel comparisons.
All original payload/final QUIT/native route audits and3physical snapshots
passed. Full256K expensive qualification deferred until an E2E winner exists.

Receipt3613919B/822files SHAfb60a042a23f4cdabc34190cdbf9b340d687d8df9bdb0eb8ef7107c1f7389cd7;
root verifier fullcache-affinity-i10-agentops-v3-root-verify.py,
analysis2dc8e57f899280db7c25ee77241fd8f6a7da40cc4aba75138525adab8957bb1e.

### Public hipBLAS binding: actual small GPU component PASS

Frozen support/blas-workspace-component-v1 manifest
3a0c3e70975fda3b6dfaaf4ada9b37d5e3d504018a92e1e65ea0398cb262ffd8,
archive23572B SHA f6942bf667009d103f982608b5d5de171a102b5e19392f0005b07429db4dca62.
51 independent host gates passed. Real pinned HIP7.14 build5.830s:
ELF9d73b81eff0093e0e149bb5559f26ba793e591b0bc295347e18c0637b00d6ab6.
Actual public hipblasSetWorkspace symbol links from libhipblas.so.3.5;
no backend handle reinterpretation and no global shim/runtime changes.

Hardware run154445/PID169256, oneGPU2,8SGEMM64^3/15checkedpublicstatuses/
16drained paired memory samples, guards and exact integer outputs all PASS.
Handle creation changed HIP free by-32MiB; first automatic warmup-16MiB,
repeated warmup0. Binding already-allocated external32MiB increased HIP free
by+33,554,432B. Subsequent GEMM/rebind/unbind/destroy samples stayed stable.
Process1.269s. Observed binding delta is real, but tiny SGEMM does not prove
workspace requirements/lifetimes or exact outputs for every production PP
shape. Do not multiply this into a qualified four-owner/model improvement.

Job0/lease0; I10 restored actual7a1b/authsmoke. Receipt40495B/54files
SHAf68a79be24366a85c676680d83690e97b3f0a6c6312d97327a18e2b4f59f90a0.
Build receipt476b040fa26523e62b43c27df8b007ca80560d711ad0200ec01c9661aa2d8ba4;
root raw/schema/library/hash replay analysis
e79b3ca8d2aaede7689153c142a7e6e39864126d938be206fc3bc38174c8b7c7.

### Two concrete explanations under test

HTTP prefix forensic: old F/tokenizer turn4 has3955 generated tokens, but next
request reads4059 and reuses only10364. Actual SSE reasoning ends inside Python
string at literal </think>; content continues the string. Actual OutputParser
host replay reproduces that channel split. Native special-vs-plain token identity
and exact first mismatch are still to be measured, not inferred from text alone.

Frozen http-prefix-forensics-i10-full-v1 manifest
8ed45b9bddd44779969863146f56fa3695d58e615974c4ee20b90d598ceb3a39,
source79147B SHA6093a5b5d32ff1b026fa20ba6bfb3a04840c56057ac2ee6e935a756bb34e8502.
11 host observer gates preserve actual canonical pump/EOF/fatal/send/encode/DONE;
an initial Queue proxy field collision was fixed before freeze. ActivePID171569:
one F arm, old5fixed HTTP requests, no tools executed, no speed/quality claim.
Trace observes raw stdin (GEN bypasses _send), stdout token IDs and prompt encode;
generate, sampling and numerical kernels remain unchanged. Same I10 restore.

Physical placement discriminator: owner1 layers13..24 currently ordered by
layer ID, so4096-row PP tail hides L22e252..511 + allL23/24, each visited twice.
Order[16..24,13..15] instead hides L13e312..511 + allL14/15, each visited once.
At end6144, actual stage_slots4096=96/main2,070,688,768B is reproduced; old
masked2,952,089,600B vs new2,953,420,800B, refill nearly unchanged.
The mask-by-logical-visits upper bound5,904,179,200→2,953,420,800B is not actual
routed bytes or speed. Current serial LOOP PP has no CPU pool; these missing
weights STREAM to GPU, so no CPU-compute speedup is claimed. Pointer-table MMQ
uses expert→slot mapping, not fixed global layer order. Protecting L24 also
preserves direct IQ3_XXS/Q5 path; L15 IQ4_XS lacks that direct path.
Independent isolated v6 opt-in prototype/host proof is being prepared; no GPU
integration or quality result yet. KV/workspace/layout effects stay separate.

### Native-token forensic: confirmed literal reasoning boundary defect

Completed http-prefix-forensics-i10-full-v1/run154627, original job1/lease1:
all five fixed HTTP responses exactly reproduced and native/full payload/final
QUIT/physical audits passed. The original trace validator incorrectly rejected
a consumer STOP after the pump had already queued DONE. It also omitted normal
RESUME/PP/REUSED records in a stricter root replay; root validation now verifies
those against DONE. Original failed receipt and validator remain immutable.
I10 actual7a1b restored, health/authenticated smoke/401 confirmed.

Raw receipt417480B/93files SHA431842fae5eb46320014f7af9c57269e25d79059db4acd06977c9ace598b1970.
Root http-prefix-forensics-i10-full-v1-root-verify.py rehashed all files, replayed
4251 wire events/7native segments/6HTTP requests, five negative mutations and
all prior runtime/physical/restore checks. Analysis
7f23d4d2fd064c7a55b7869ac0d3ab1e2a120c659866d06cccbb017b4b59bfcd.

The3072-token reasoning segment contains six text spellings of </think> and
zero special248069 tokens. OutputParser treated the first ordinary sequence
[510,26003,29] inside a Python string as the reasoning end. Next rendered prompt
first differs at absolute token12123: ordinary close became [198,248069,271]
(newline, actual special close, blank line). The following883-token native
segment contains the actual special248069. Next request14423 tokens reuses10364
and reads4059; this is measured native protocol, not a hypothesis from text.
No tools ran in the fixed replay, and diagnostic timings are not task speed.

Existing tokenizer five files copied from MI50 to NC for real token-byte replay;
manifest995be6b294a5f2cff495d9c35414e9788e4f004826079a1a31014c1e65a139e6.
No tokenizer reconstruction or model redownload. A narrow opt-in token-aware
function-format parser is under development. Correct reasoning state may also
activate the intended3072-token wrap budget; resulting model trajectory must
be qualified semantically, not called an exact numerical optimization.

### Owner1 physical order v6: independently checked and built, strict gate active

Frozen fullcache-phase-controller-i10-v6 source manifest
972bc3ca13f84b9569e6292155c392caa687d8f91369ee885fff6b5e9655fd0b;
full patchb2330e7d552b61e01f07fc08c27fdbb264413d49b7c9cd5aecef8106dff1377a;
packet516667B SHA71d1b2dd1da3b2bfa4fb9bc73f5eea6741b42e52fe0c6aeb18d9c9439c1a5e03.
Only state.hpp/start.inc differ fromv5; other11files exact. Runtime flag
STRATA_UD_FULLCACHE_OWNER1_ORDER0/1 changes initial physical owner1 order only,
with one mapping for sizes/admit/audits/native route witness.

Root reviewed the full incremental diff, independently reconstructed both
patches/all13hashes, reran actual extracted host startup/mapping plain+ASan/UBSan:
24576identities×3layouts,141negative,768W1/W2witness,64tail/layoutcases PASS.
Root host receipt8f585918cd02b339413cd804384e66e55913836f256440cb22d106c9bd022dce.
No GPU fit or original-byte readback is inferred from host mocks.

Actual pinned HIP build85.859s, noGPUdevices. ELF
1f19cdbd82b96a1fcc30425d3694f40fa28cb391517713754b6afbbdfb2efeea;
kernel archive6a14e454 unchanged; build receipt
01de3c976539c003b603ce82077f9607c9d35bf759669e3d54a13689aad78a9e;
source receipt13cfd37a6b9ab07fdfa80e0fd29a9fd4e10ac7086d3188b1126145502bfbb238.
An initial launcher quoting SyntaxError occurred before remote code executed;
corrected detached launch completed successfully.

Active fullcache-order-i10-state-v1/PID182315: samev6ELF off/on,
phase2/refill2/AUX1 both. Sixteen unchanged native requests, strict previous
canonical state/output/MTP checks, full initial/postcapture/final expert audits,
9drained physical snapshots per arm. Frozen existing STOP/live/remount contracts
are unchanged. New mask validator replayed64actualv5 masks,64explicitly synthetic
on-records,18negative controls and2owned-env cases before launch.
Runner manifest324921957c0e6fdb165778229da74346cd044a51b0eec88ece021f496d7fa241;
source93221B SHA9fd57f071bb80873db7e00552f569563846eca5dc842307ed8c3615224db6d6f.
No automatic weakening on mismatch, no speed/AgentOps/256K/admission claim.
Existing lease restores actual I10. Do not build/extract on MI50 during this gate.

## Stage II — owner1 physical order: strict hardware state PASS

Fullcache v6 `STRATA_UD_FULLCACHE_OWNER1_ORDER=0/1`, same ELF1f19cdbd, REFILL2/AUX1, original UD payload, context/KV/reserves. Run `mtp-serve-run-20261204-160244`, PID182315, job0/lease0. Both orders complete 8/8 requests, including PP4096 STOP, recovery, live append32 and equal remount. Root replay independently validates all 68 archived files, raw RESUME/PP/REUSED/T/DONE/STOP, all 64 physical whole-expert mask records, full initial/post-capture/final payload audits and 18 quiescent physical snapshots. Both arms match the earlier v3/v5 canonical committed state exactly: 28 owner records +7 tails each, SHA3766fe8016303ca72b9bab9b31b83077b757d906800be8993c564c743e2134cb. All native expert routes hit; no arithmetic relaxation.

Receipt208641B SHAaf0f2828a7446d3fd601ac14b0e9a83e1458c81811f419f25a8887128b0baa99. Root analysis `fullcache-order-i10-state-v1-root-analysis.json` SHA2a4d61020455818884676271b765b2ae2cf0719b9a8a223c6a9cd5556df9da0e. Actual I10 ELF7a1b, healthy/authenticated smoke and unauthorized401 restored. HASH1 timings are diagnostic, not E2E speed qualification.

Physical owner1 order `16..24,13..15` protects the twice-visited core from the temporary PP tail loan in this gate. At actual PP4096/96stage slots the old masked2952089600B is twice visited; new2953420800B is once visited. This is a byte×visit accounting bound, not actual routed traffic. Total refill9420544000→9421875200B is essentially unchanged. Do not expect a refill-volume win or full256K fit from reordering alone.

Clean ABBA `fullcache-order-i10-abba-v1` now frozen and launched, PID190596, run `mtp-serve-run-20261204-161751`. Same v6 ELF and refill/affinity, only physical order changes, HASH0, old11requests×4. Manifestd04278c80885e8ea1fb59678d7294589163d6e786d11eb0806dd90b5220a9373; source88940B SHA78754b74409e1eadb655699ccdd8104e1ea90fd6a471e9cda98970abd27c4a09. Requires the successful strict state gate and exact outputs/MTP/counters against prior fullcache. At this entry it is RUNNING, not a speed result. C04 remains a known wrong response and cannot qualify AgentOps.

## Stage II — token-aware reasoning boundary: frozen host proof, live qualification next

Independent general prototype `http-token-boundary-i10-prototype-v1` and root replay confirm the native forensic root cause. The first3072 emitted IDs have six plain `</think>` strings and zero special248069. Legacy parser closes on ordinary token29 at generated position1762; actual special end is position3329. The next normal HTTP serialization injects a special end at absolute prompt position12123, breaks conversation-prefix reuse and forces repeated prefill.

The opt-in model bool `reasoning_end_token_aware` validates function-format, one atomic specialID/bytes and not-stop-ID before GEN. Service passes boundary authority only with that actual token, including normal budget/retry append paths; ordinary identical strings remain text. Default false preserves the legacy path. Both server and frontend overlays must be deployed together. No native/GGUF/quant/LoRA/sampling change, no identity alias or raw-prefix substitution.

Frozen archive317524B SHAe1d4cd4a1052e9e6adb0fee2e407bb8f0faa8a7e6633c2c297be6215de763af5; artifact manifest70e3f49c82255bbb6b8e73259a03a8edb432186118e10b30b936d4a9349fa2a5, source manifestf5924ff2b4f75d9381e1974a40fd561b644b790a8be61b998bdd4c7048a825ea, patchb7511fc550575d39bc9f4e2e1b92f1d2e4164b7a281175c52cd0109c0422f4da. Candidate server1a2cece36f1407f1439d6764e8e99d921a09f9aab2c86b167fe416399ed9c294 / frontend00c8ed53905be76c62ae03118d3f99e2230ca114eecc0c084981a95f5f3ebed4. Runtime diff58+/16− in2files.

Root checked all22 frozen files and reran source reconstruction/AST checks,145 host tests (23new+122existing,0errors/failures/skips) and canonical replay using the actual verified tokenizer. Default-off4194 token feeds match legacy. Real OutputParser→OpenAI fields→Service.encode_prompt changes only the assistant boundary: old next14423IDs/LCP12123, corrected14421IDs/LCP14319/14319. Functions/argument strings exact, other10messages and schemas untouched; fresh PromptEncoder, no-cache and store=False agree. Root receipt93f601bebccd9968e838548491016eb493539cb8caae557cf3711708988b268f.

This is fixed-token host proof, not live reuse/speed or quality. Correct interpretation also restores the ordinary reasoning budget: after3072 actual IDs the existing wrap adds18IDs and leaves1006 ofmax4096. The future generated trajectory can therefore change. Next gate uses fresh pathfixed AgentOps tasks on the same production I10 native ELF with both overlays and only the bool false/true; budgets/oracles/context/cache unchanged. No Stage-II candidate is promoted by these host results.

## Stage II — owner1 physical order: clean ABBA measured

Run `mtp-serve-run-20261204-161751`, PID190596 completed job0/lease0; I10 actual7a1b/health/authenticated smoke restored. All44 native requests match prior fullcache outputs, finishes, MTP, resume/read counts and both ABBA repetitions exactly. Root replays all88 receipt files, raw protocol, physical mask geometry, original-payload readbacks and48 quiescent physical snapshots. Receipt322095B SHA90aa7ff62cb2b578d142abbf0ebd50c7ed733a288ccc6733b3c195a3e167e4ef; root analysise9f517e721bff7ad4659e93c136266d1793a21f926b6952d05eb19171d962cf4.

Same v6 ELF, REFILL2/AUX1, only owner1 physical order0→1. ABBA means:

- Cold6144 PP18536.70→18286.10ms (−1.352%); TTFT18540.892→18290.199ms; wall18841.179→18590.840ms (−1.329%).
- Live append32 PP931.35→913.55ms; TTFT935.647→917.610ms (−1.928%); wall1236.463→1218.335ms (−1.466%).
- Remount append32 TTFT1117.618→1097.265ms (−1.821%); wall1417.857→1397.628ms (−1.427%).
- C04 same479tokens/MTP222/256: PP2431.00→2365.15ms (−2.709%), TG9223.10→9221.00ms (−0.023%, noise), wall11655.114→11587.269ms (−0.582%). Still41/43 wrong; this does not qualify AgentOps.

Keep the physical order in subsequent lab work as a small exact PP improvement, not a decode solution. It does not remove the per-phase refill volume or increase headroom: tightowner1 minimum physical free remains38445056B (~36.66MiB), not the required production reserve. Full256K/admission remains unqualified and this controller is not promoted. Do not add this percentage to prior affinity or I10 results.

## Stage II — fresh full-resident profile and parser AgentOps queued

Active diagnostic `fullcache-natural-profile-i10-v2`, PID201876. Same v6 ELF/order1 and original11 native requests with exact output/MTP checks; rocprof attaches only around C04,20seconds. Manifest8e85f10c32018bb0a3ad062bb46e72dc45ca57c83bbdaf6e06881120e424c627; source93922B SHA895c0e2ad5012df6d38f710d48642e0658cef5b1e10bf578a2c8c2a22a7a1a5a. Root host8 filesystem/unchanged-GEN-AST checks PASSb6468fbcc85a6e382548f3defef5c66b136b49b357f9a8d8d0436c13a0f33ab5. Natural profile v1 was never transferred/run: a clock patch failed before a dependent freeze; its incorrect prepared clock claim is rejected in the disposition receipt, v2 contains the implemented calibration.

Prior I3 trace's nonzero QUIT was traced to a root-owned `/tmp/rocprofv3_attach_<NSpid>.pkl` left by the root tracer in sticky/tmp. New helper proves native ELF/UID/GID and namespace membership in the pinned Docker container, requires that exact file absent before attach, waits for tracer exit and restores ownership only through a verified regular single-link fd. No unpickling, file deletion or global ptrace/sysctl change. Error path waits for bounded natural attach exit; if it does not quiesce, ownership repair is skipped and the existing failed lease must retire the lab container. Trace times are diagnostic; actual timestamp coverage must be checked before attribution. Native graceful QUIT and I10 restore remain required.

Next already staged, NOT_STARTED: `http-token-boundary-i10-agentops-v1`, fresh O/T three-task comparison on the same production I10 ELF/argv/env. Both candidate Python overlays mounted in both arms, only `reasoning_end_token_aware=false/true`; same pathfixed tasks, max4096/12turn/high and budgets. Root independently reran76 harness checks (root receipt847ba23c1e9cc56788827cf253c64cc4e6677151c4240cc273f6476e8a84b8f4), froze manifest666bbd2daa4971f1bb395230222bfc10d92d1060fbfa867fc66c9ceaac3d7adb; source206828B SHAbec98454cd4c4bc4876f25c8ad792b8f928ec00f22f4f82ef236f18c5604bc56. MI50 read-only actual source/build/release/fixture prerequisites PASS e66b8fae4cf928801491f12f33ce64f730b58dda875f4e1bfaa6ee9c89f08818 before any model lease. No per-token/generate wrapper; ordinary DONE/gracefulQUIT hooks exact to prior qualified v3. Startup observes the actual Service/model_settings flag and engine.spawn. After profile lease completes/restores, launch this pending runner once; do not duplicate any active run.

## Stage II — full-resident diagnostic v3 captured and verified

Profile v2 failed before usable capture: rocprof buffer flush tried /app/.rocprofv3, which the native UID could not write. Native aborted; the existing failed lease restored healthy I10. This is a profiler working-directory failure, not evidence of OOM. Preserve failed run mtp-serve-run-20261204-164021, receipts145346B SHA762cca09a883f77e8f9502e2c576fe52dbcd1333d95c2b09e1d2b2cd9b1b40fe.

Fresh v3 uses -w /trace and prevalidates native-owned writable profiler scratch, keeping host security policy unchanged. Run mtp-serve-run-20261204-164522, PID206440, job0/lease0; all11 native requests, exact outputs/MTP/resume/read counts, full original-payload readbacks,12 physical snapshots and graceful QUIT passed. I10 actual7a1b and authenticated smoke restored before the next lease. Manifest e85de527de12cdfa06d0059b233b27640cd8285d9a07ff106168b5145486769c; source94333B SHA392070bcebfcd7893f63eaddae115eeb91b7fc3329b9b2c9d0334c03e17a9abd.

Receipt archive23842635B SHA6e5bfb2129246076b133ca8373a37736a42de39b32900ce57e70c99bf221350c, all65 files independently verified. Generic collector's30MB/file guard initially rejected kernel CSV247697155B and API CSV56591074B. Its partial812B archive is preserved. Dedicated collector a3c03a2fa4c5c105a06437cc396da50190d2987966d3abe317829a90d839f286 retains original restore/redaction/type/hash guards and permits only those exact two CSV paths, sizes and headers. No raw log edits.

Root protocol replay749fa2cc338d8b5b1aee508413e21a7a1398117a82d14110a3af1b2b0f53eb4f confirms same479 C04 tokens, MTP222/256, PP2382.7ms and traced TG10268.6ms versus clean order1 mean9221ms (+11.361% observer effect). Known C04 semantic failure remains. These are diagnostic timings, not a speed claim. Trace coverage and clock mapping are being checked before attribution. Tight owner1 minimum physical free38342656B; production admission and full256K remain open.

## Stage II — actual-PP public workspace component ready; live parser gate active

Root reviewed actual operator geometry/lifecycle and independently reran72 host checks plus323 extracted assertions/37 rejection cases in plain and ASan/UBSan. Root receipt8949de6346a2adb6f4d3875988f180f16ed6725e29ed0d7decb2afff30702af8. Component blas-workspace-pp-shapes-v1 frozen manifestdb25adc48829168bcf6cb184afa79a4d72c51be4da4570bc705537135cc51160; archive33656B SHA0ed263eb02efdf2c2a5e1ce628c92ee3618081f1d4afb1d55539f098bade691d.

It covers22 actual I10 F16/BF16→F32 PP geometries,176 GEMMs, including beta N48/ldc96/offset48, automatic/bound/rebound workspaces and drained unbind/park. HC4096 is excluded because actual production uses the clone path. Strict output equality, numerical deltas, guards and detached-buffer integrity are separate. Maximum requested user allocations308283904B, not a library-memory bound. HIP build/GPU/model qualification remain NOT_RUN; do not build on MI50 during the active AgentOps gate.

Parser http-token-boundary-i10-agentops-v1 launched once, PID215887, run mtp-serve-run-20261204-165743. Fresh O/T tasks with one I10 ELF, both Python overlays in both arms and only reasoning_end_token_aware false/true. At this entry O is active, no completed task result or speed claim yet. Ordinary lease will restore I10. Next: finish quality/time-to-tests-pass, use new full-resident profile to select a kernel/runtime discriminator, then actual workspace component if still justified. No Stage-II production promotion.

## Stage II — public workspace actual PP shapes qualified; runner metadata corrected

Public hipBLAS workspace component blas-workspace-pp-shapes-v1, run mtp-serve-run-20261204-170312, job0/lease0. Actual pinned HIP build5.2277s, ELFafbcb89b3c92a1a3384b159f5b6013bdb2ee73f5a7558c96d5aedfaa3266e4f6. All22 shape cases/176GEMMs STRICT PASS in14.5244s, including F16/BF16→F32, beta/ldc/offset geometry, rebind1, drained unbind/park, rebind0 and after-park GEMM. Exact outputs, stable double memory samples, guards and detached/input-buffer immutability pass. Every public bind frees33554432B of internal HIP allocation; subsequent rebind/park deltas0. The initial QKV32/router32 products still lazily allocate4MiB/2MiB respectively, so binding does not bound all library allocations.

Receipt74536B/48files SHA30328e27f5b31fd91216d1a148b30af5f872a34bcd20b119467d5a3110e8f83b; root independent raw validator77b04f3de6ef7809041bd55ce6cf39f95d7957f3e614bbd66bfe2f06546a8f5d. Actual I10 healthy/authenticated smoke and ELF7a1b restored. This is a component result, not model headroom or admission. I10 owned Prefill already omits its unused user workspace (SKIP_UNUSED_GEMM_WS=1), whereas fullcache borrowed-tail keeps it. Thus the proposed32MiB/owner gain applies first to the fullcache borrowed layout, not automatically to I10. A runtime prototype must bind through public API, check errors, explicitly detach after the existing drain before tail refill, and preserve the separate rocBLAS/Lt handle contracts.

Parser AgentOpsv1 run165743 failed before any real task: its driver supplied3extra identity keys to the unchanged harness metadata whitelist. Native warmup/shutdown and I10 restore passed; no quality/speed conclusion. Failed receipts229558B/69files SHA48cd9838caacf7d4f7cf49f48ef729113922d17e004157c1deb43fcc69acdf2f.

Fresh v2 keeps identical model, Python overlays, native ELF and task/budget settings. Only runner identity metadata is corrected; policy/source hashes remain outer receipts. New actual-CLI host check uses the complete pinned harness+reference/golden fixtures, accepts both O/T whitelisted records and rejects each of3extra keys before Docker/HTTP/tasks. Host77 PASSbe7bb34fff60b8ba1b348d60ab695874627debd0b37948f53d06eff1b23244bc and MI50 preflight78c4acdc53100af0e4b649ff7b94bb09abecd8d4f2e542170c0d20d7efb17209. Manifest3a7227a499b42fdb8f2c1adb1482e9a3cea47db4a7ab74def37ee1034d88bcd7, source209096B SHA1097d41a44ac123f6e5c33d71526e2d07d16cd00f57e7db53be74b005391c202. Run170638/PID224510 active; O3/3 passed, T pending. Do not build/extract/compress on MI50 until it finishes and restores.

## Stage II — I10 token-boundary task gate: correct but no observed speed gain

Run mtp-serve-run-20261204-170638, PID224510, job0/lease0, actual I10 ELF7a1b/healthy/authenticated smoke restored. Both O/T solve3/3, same application trajectories, tool arguments and final patched source. Tests-pass340.2467062→340.7678334s (+0.15316%, noise, one O/T). Tasks: parser111.255811→111.190303;tokenizer138.583901→138.878018;config90.406994→90.699512s. Each emits9034tokens, MTP4029/4945; no speed qualification or promotion.

All832 archive files verified, archive3723117B SHA13e640bef701d1ae66836e86891157b3bdcb0da6a9b2b605c2f23219f5d2bd88. Root independently checks actual policy0/1/special248069/source/ELF, harness+golden+image+sampling+budgets, initial failures, final tests-pass, unchanged checkout during test, final file hashes and canonical application trajectories. Root receipt3acfab7bb374da5a35ea4670644d1fa7fcc8b049d8160ba3efc56fcb1b069309. No native bit-state claim from an HTTP trace.

The previously proven false plain-string boundary occurs on the fullcache numerical trajectory, not this I10 task run. This negative I10 discriminator does not invalidate the host fixed-token proof; next live test must use fullcache, keeping both arms on the same fullcache ELF/layout. Do not repeat I10 timing to manufacture a gain.

## Stage II — root verified profile attribution and chosen next kernel

General analysis21e2048d / JSON1ab289e171ee663570e750cae8931941dea998adfbcee204080d7f9888f9c320, support/fullcache-natural-profile-v3-analysis. Root separately recomputes raw firstT→lastT and interval unions, receiptfb5b11d8d5d414b98a62a5b90032e77a035ed545d753ce94484addbdff73a005: wall10267.504501ms, kernel union9641.963065, globalidle625.541436 (6.09%), Q5_0 down7680calls/807.905875ms inclusive (7.87%). Traced TG is11.36% slower than clean; PP first164.870ms incomplete. No family/API sums added to wall, no occupancy/HBM claim.

Main remaining cost is GPU computation: signedQ6 union1939.960ms, HC1756.874,IQ3GU1265.789,Q8dense1101.051. Full-vocab head318.071ms is distinct from MTPdraft86.071. All841066 ordinary decode records correlate with launch APIs and18453copy-kernels with hipMemcpyAsync; no SDK dropped-record counter. Historical small peer handoff adds47.8–50.8us, enough to consume ideal half-split benefit of QKV/HC; do not re-run the rejected helper without a new mechanism.

Next cheap discriminator: unchanged native_down_lds_kernel<Fmt<6>> instead of legacy Q5down for actualUD K640/N2560/tail_off0/mode7–8. Same lane/k/dot/reduction; narrower grid may lose at small groups. General prepares NC-only component with actual bounded donor rows, rotations, repeated groups, changed graph inputs and strict bitwise/guards. No hardware result yet; original UD bytes remain intact.

## Stage II — public hipBLAS workspace runtime v7 built and under state gate

New default-off STRATA_GFX906_PREFILL_HIPBLAS_WORKSPACE: checked public bind/rebind, explicit drained nullptr/0 detach at initial borrowed attach and final park before expert refill. Separate tuning handles rejected, off retains prior shim, fullcache skip0 required. No changes to global shim, kernels, expert payload, admission reserves or buffer sizes. Failed bind/park aborts before native map publication; no continuation after partial park is promised.

Root actual-method failure-injection50assertions plain+50ASan/UBSan PASS, independent review found no blocker. Source manifest0de89d647907cae317a7b7a025211fa92da1c24e3529335c63032a0515a4b89f; archive535142B SHA94eb86c0114f8e10ded32473fdef9310849881d5dd34cd42a8e040cd3601a79f. CPU-only pinned build57.20296s, ELF4829639f0fae4bc54876102c3aa9a3f6c7a4794f129f39481d7629f988ac9eda, unchanged kernel6a14e454, source-receiptbfd56932034cf006ff943a91b3150bf444964264ec0ac26a94c8b77e8b83e4c8.

State runner fullcache-workspace-i10-state-v1 PID239528 active. Same ELF/order1/refill2/aux1, only flag0/1, original8requests×2 includingSTOP/recovery/live/remount, whole payload/state/physical ledgers. Host replay8v6requests/32masks +7negative bind records +2env cases, actual remote source/build/I10 preflight PASS before lease. Manifest027217f7adb54de50bfdfd26504552692aa8905868b17f137869841f1633db12; runner91884B SHA099e3f15994c4c9bcf3f9edb6ba17ec57a3e095e91abf5012f501df253a340c1. No runtime-memory gain, performance, full256K or production admission claim until measured.
## Stage II — public hipBLAS workspace v7: exact state и 128 MiB свободной HIP-памяти

Runtime `fullcache-public-workspace-i10-v7`, ELF `4829639f0fae4bc54876102c3aa9a3f6c7a4794f129f39481d7629f988ac9eda`, kernel `6a14e454` unchanged. На том же fullcache owner1-order1/refill2/aux1 сравнение только `STRATA_GFX906_PREFILL_HIPBLAS_WORKSPACE=0/1`. `fullcache-workspace-i10-state-v1`, run `mtp-serve-run-20261204-172607`: job0/lease0, затем actual production ELF7a1b restored.

Все16 requests, включая STOP во время PP4096, recovery, live append32 и conversation remount, прошли. Неканцелированные outputs/MTP и56 owner+14tail state fingerprints точны. Все56,177,459,200B исходных экспертов проверены;18 quiescent fdinfo snapshots, zero eviction. Root повторно проверил69 archive files и raw validators, не только summary.

На каждой карте HIPfree ровно +33,554,432B, суммарно128MiB. После request_complete owner1:46,006,272→79,560,704B HIPfree. Минимальный физический свободный VRAM owner1:38,457,344→72,015,872B (~36.7→68.7MiB). Process-resident reduction после финального remount:[33,587,200;33,558,528;33,591,296;33,562,624]B; небольшая разница относительно32MiB — allocator granularity. GPU0 system-free delta меньше process delta из-за внешнего non-engine VRAM, поэтому системные и процессные счётчики не подменять.

Это exact memory improvement в fullcache prototype, без speed/AgentOps/256K/admission claim. У I10 `SKIP_UNUSED_GEMM_WS=1` нет такого user workspace: флаг нельзя автоматически включить в текущем проде. Остальные lazy allocations BLAS остаются, полный future-allocation admission ещё открыт. Archive207067B/69files SHA256 `557718d093396f49c0b2761cfd212e4b918970731f837af32078ac16502b5ad7`; root-analysis SHA256 `7e02f52e212b2fe0ce5e445072e8d22e8c2f7b4349d1b723ac2c9c0f7b7d262f`.

Следующий kernel discriminator: Q5 down LDS, 7.87% inclusive union свежего decode profile. Из оригинальных GGUF извлечены32 down projections слоёв24/39 (36,044,800B), metadata/header/ranges сверены с pinned inventory и отдельно перечитаны из originals. Fixture manifest SHA256 `10e79f4f08c234b5b496df5eb57267528f17068e47c7238ae04beeec8d2bddc3`; никаких re-quant/conversion. Component ещё не запущен. Параллельно подготовлен `http-token-boundary-fullcache-i10-agentops-v1`: обе arms v6/order1, меняется только token-aware parser bool, workspace v7 туда не примешивается;79 host checks, ещё не GPU measurement.

## Stage II — Q5 down LDS: actual UD component PASS, native model ABBA active

Default-off `STRATA_GFX906_Q5_DOWN_LDS` выбирает существующий `native_down_lds_kernel<6>` только gfx906/mode7–8/type6/K640/N2560/drow440/tail0/cap10–20. Математические тела unchanged; gridX320→40, block256/LDS2880B. Fixture32 actual down tensors,36,044,800B из исходных слоёв24/39, отдельно повторно прочитаны originals. Source3files: iq kernel, standalone probe, CMake; прочие kernel archive members bit-identical I10.

Pinned CPU-only build115.1394s, no GPU devices. Serving ELF `cde8b7ee142ca4199cec6aaa6b759f052c0ee06fd61bd12c57595eb0602f7735`; probe `ba226ff4f140a48f0bbfe26ca9f80981387fa44b168aab1a543a1c09ab35b4d1`; kernel `bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1`. Component run `mtp-serve-run-20261204-174946`, job0/lease0, actual I10 restore verified. GPU0/2:18 strict cases/54 changed-input patterns/1792 timing samples, graph replay/guards/immutable inputs and weights PASS.

Graph W2 distinct GPU0 108.661→86.691us, GPU2 109.208→86.961us; W2 paired99.215→55.072us and99.639→55.186us. W1 distinct56.529→47.935us and56.764→48.026us. Small component cases regress, but their explicit gy1 control differs from production resident gy0/cap dispatch; don't transplant those percentages to production small groups or invent a route guard from them. No E2E gain is claimed from micro timing. Raw archive306611B/70files SHA256 `1b6afd062799bbd3841fee08e4755649af70e4b2172edb848d4f1f45f57bfd3e`; independent root analysis `69acd7c4dbe634809a5bea513705fa8f76d53858e5e6ad808e17b80bc9d5872c`.

Native model discriminator `q5-down-i10-model-abba-v1`, same ELF/only flag0–1, order C0/Q1/Q1/C0,40requests. Host111 PASS, frozen manifest `d321b7a4fd051ffde4531aef94f56170fcc4ec4db3d5ee1aa7773fe22f31a8a9`; archive33095B/26files `87a80db301ebd8f78ee906a9b8173a33ab54ad3dc345af687746b31bf0476e06`. Root direct-I10 reference check and actual MI50 build/source/component preflight PASS. Launched once PID267530 after parser lease restored. I10 split10/23/36/KV32768/15887slots/context393216/reserves1600/2300, no fullcache/parser/v7 mixing. This is a cheap exact-output performance screen; separately compiled state diagnostic, real AgentOps and long-context remain later gates only if model gain is credible.

## Stage II — token-aware parser improves the triggered fullcache AgentOps trajectory

`http-token-boundary-fullcache-i10-agentops-v1`, run `mtp-serve-run-20261204-175258`, job0/lease0, actual production7a1b/healthy/authenticated smoke restored. Both O/T use fullcache v6 ELF1f19/order1/refill2/aux1 and identical Python overlays; only reasoning_end_token_aware false/true. Workspace v7 is not included.

Both3/3, zero tool argument errors. Sum time-to-tests-pass377.5554153→350.1210537s (−7.2663%, one O/T). Parser108.910566→109.019278s and runconfig114.250854→114.219203s keep identical application trajectory and final source. Tokenizer154.393995→126.882573s, different trajectory/final source, both tests-pass. The latter emits4193→3626tokens; next tool-return reads4059→107tokens (cache10364→13753), PP17657.3→1955.0ms. Thus gain combines prevented re-prefill and changed generation, not a kernel throughput improvement or exact model optimization.

Root independently checked all842 archive files, actual flag/special248069/source/ELF, identical harness/image/budgets, initial failing tests, final passing tests, no checkout mutations by test runner, final source hashes, native DONE/graceful QUIT and original payload/all-hit runtime validators. Each arm24native requests, all observed native routes hit. Receipt archive3837482B SHA256 `a9ff78232ecc8ea93149b3e487de6f510e9fbce3af165a94a4e403f8fd49dca5`; root analysis `9b2812fd3af745a86126e071769ae615ad36506052f031fd7e0acd57d5e06f9d`.

On separate I10 gate the same parser was trajectory/source-exact and speed-neutral340.2467→340.7678s. Fullcache350.121s is still slower than those I10 totals; no Stage-II production promotion, no full256K/admission claim. Keep token-aware parsing in subsequent fullcache lab configurations, with independent quality verification whenever runtime changes the trajectory.


## Stage II — Q5 LDS model discriminator completed; exact state gate follows

q5-down-i10-model-abba-v1, run mtp-serve-run-20261204-181150, job0/lease0, actual I10 PID271531 restored healthy/authenticated. Same serving ELF cde8b7ee, only STRATA_GFX906_Q5_DOWN_LDS=0/1, I10 split/KV/15887 slots, C0/Q1/Q1/C0. Root checked all80 receipt files, all40 requests, actual native graph symbols/counts/shapes and exact outputs/protocol/MTP against direct I10.

Fixed C04:493 output tokens,229/263 MTP in every arm. TG ABBA [10604.9,10518.9,10482.2,10562.9]ms; control mean10583.9 vs candidate10500.55ms, −0.7875169%. Both Q timings below both controls. Wall13454.055→13373.735ms, −0.596993%. PP2869.65→2872.65ms (+0.1045%), cold6K16908.2→16903.0ms (−0.03075%), live32 TTFT1138.832→1143.039ms (+0.369%), remount1317.629→1320.178ms (+0.193%): no TTFT/prefill gain. One-shot C04 remains the known wrong41/43 result, so this is exact decode speed evidence, not time-to-correct-task improvement.

Archive167598B/80files SHA256 b1264a0c7779eed68673af66103f4c30e278873b37b3692e7600ec592dfe4e4f; root analysis597e6fd0a5da365d63559d24fb44d333dc0ed2d1f57208ff2fe52f4f01bf0d19; summary2b8a850d09d57c3004d46c39f2d213297e73ba7bd362a9da4b7ecdeb6b6dc329.

CPU-only Q5 state diagnostic built after lease restore in17.2444s. Existing diagnostic patch a791bdae04f57e5d3d6cf3419f5bfac20a9ba07bb5f878cd15fa795c172dfacc, no arithmetic patch; generate455f6b7a→4e8865a7, ELF d1a584f6b2be1e092ec78b5c1d058a8e545648299a83e9beb0b05fdd77977a88. Kernel bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1 matches serving Q5 exactly. Pinned image/no GPU devices/networknone; build receipt1fdb149624bbdc60d5a53f86b452d759960f2af9e6cb6999d124f1aaf6cb8c6a. Original16-request state harness being adapted NC-only. AgentOps Q5-only canonical I10 Python package prepared but intentionally NOT_FROZEN until actual state proof. No new promotion yet.

## Stage II — ragged/API client failure preserved and corrected

fullcache-workspace-i10-ragged-api-v1, run mtp-serve-run-20261204-182605, job1/lease1. Native engine actually emitted five fields: PP 4095 4095 17276.2 237.0; test client incorrectly asserted three fields and stopped before completed DONE/refill/memory sample. This is a harness failure, not an OOM or model verdict. No complete request, no memory/quality/performance qualification. Keep all logs unchanged. Archive100370B/68files SHA2561ad3ddc24bdb894c06d74143cc927e3a83b30c21aeec341a28df6310da96f53a, all files root verified. I10 restored PID279340/actual7a1b/healthy/authenticated.

Corrected v2 parses the real five-field native PP format with finite positive timing/throughput and exact4095/4095 counts. Root replayed the actual failed-v1 protocol SHAffd8a2ba24f0a26b8eb1c8f4692983f6e36cc8a870f04afeb51854bb60d02d10 and rejected 3-field/nonfinite/invalid-count/nonpositive/extra-field records. Native ELF, packets, options, model and memory policy unchanged. Host65positive/59negative remain only host evidence, not hardware qualification; that count did not protect v1 from a false protocol assumption.

v2 frozen source55733B/41files SHA33fff6da8308459c335211219c995b9733f8afb9b02c6cd7b15cee711d3231b8; manifestca81b534c5aa0143d9a3057c136dfcca62a9428bad3254af23a930c3a576cf6f. All transferred files and prelease build/prior-state/actual-production proof verified. Launched once PID283392, run mtp-serve-run-20261204-183452. Two identical uncached PP4095/cap16, one v7 process, workspace1, biased stochastic target/greedy drafter. Three quiescent memory samples; no peak/universal allocation bound, full256K, admission or speed claim.

## Stage II — Q5 committed-state qualification complete; AgentOps running

q5-down-i10-state-v1, run mtp-serve-run-20261204-184339, job0/lease0; restored I10 PID292479/actual7a1b, health and authenticated smoke verified. Same diagnostic d1a584f6/kernelbf34, C0/Q1 differ only Q5 flag.32/32 requests;15 noncancel perarm,60 owner+15 tail canonical fingerprints identical, including active KV/recurrence/PLE/draft/tail. First10 match actual qualified I10 lineage. STOP observed17tokens in each arm, but canceled counts/MTP are not an equality claim; correct C04 prefix and post-cancel reset/remount passed. Real cap2 W1 on C04/I01/I06, actual C04 W2=263 each;18 captured frames preserve node shapes/counts and show legacy→LDS. No state timing claim.

Root independently verified all110 archive files, recomputed canonical/raw fingerprints from engine logs, replayed native protocol, source/ELF/flags and capture checks. Archive275493B SHA6503ccc3365e0be9dea36fd27997fae9d387fcef85455f44198708c3b0ca335e; summary45b9a636d98740e8fc5876d84623918aea7fe8e156ac8794205e4ba1dbfcff14. Root analysis SHA 58876c68088b3a681e83920d5f758b6a50bb515dd27c579555cfc15f4d3edbb4.

AgentOps q5-down-i10-agentops-v1 frozen41files/archive205890B SHA d6c653ed8eecc78863737f3077811c2c0a6b95ca3d72ae08fcbe3d1537127bd6, manifest69aa65a6f6758ebaa6650cb3c40b85ac03b7db668e9379ddc9a543926f91e045. Root+general review: canonical I10 Python9a591/f682, identical candidate servingELFcde8, onlyQ5flagO0/T1; no parser/fullcache/workspace mixing. Fixed classification: task failure remains QUALITY_FAIL; successful tasks strictly require same trajectory/finalsource. Qualification summaries explicitly tied to actual completed model/state remote runs. All remote preflight passed before lease; launched once PID295589. Three genuine path-fixed tasks, same budgets, actual run_tests required. Await result; no speed/quality claim yet.

q5-down-i10-long-v1 prepared NC-only, NOT_FROZEN/NOT_RUN. Reuses actual I10 long runner and10 oracles/26requests (cold10K/64K/128K/256K, cached append4096/512/405/141/32, remount32). Requires all26 original I10 output/protocol/MTP signatures. Actual state and AgentOps proof required before start; no new393K test or sustained256K claim.

## Stage II — ragged v2 coverage failure; valid dialogue v3 prepared

v2 run183452 completed two actual PP4095, three quiescent physical memory samples and naturalQUIT/final payload readback, but each generation emitted only EOS248046/MTP0/0. Required W2>0 correctly failed. Root decoded I06[:4095]: it ends inside a filler JSONL record and omits the question and assistant suffix. This was an invalid decode-coverage input; do not treat it as stochastic MTP qualification. job1/lease1, I10 PID285386 restored healthy/authenticated. Archive102054B/71files SHA070c85e60fcbdf824f646b149f24c124d13ad2af8ddff2578bf0e6854e5c7a97, all files verified; root-analysis explicitly PREFILL_ONLY_COMPLETED_DECODE_COVERAGE_FAILED.

Observed first request process VRAM increments [10838016,35696640,35106816,37949440]B; second request +8192B each owner, no repeat HIPfree change. Owner1 physicalfree114618368→78921728→78913536B; these completed prefill-only observations are not the full W2, transient-peak, allocator-bound or256K verdict.

v3 keeps same v7 ELF/workspace1/sampling/bias/seed/cap16 and exact4095 geometry; removes only final whole filler JSONL records (120→79), preserves the unique REQ-0427 record and complete question plus last96 assistant token IDs, fills only irrelevant padding. No EOS ban, forced output or seed/output selection. Actual tokenizer roundtrip and valid JSONL/question/suffix checked; reproducible make_prompt.py; derived IDs SHA4973aecf1401e8af2bb30cee379d9ec23d01b659a7d9210c9b7f14f68ab160d0. Host72positive59negative. Frozen44files/archive62719B SHAf71d9bf5db49953c84610952af9ba99a10d0107dc37c8fc78faa6712aa6af098; manifestd0193f22aea0069a9de76145c0c65ea4fdd181f7dd9e3ee9e0dce4e2d6b7195e. Transferred/preflight verified, NOT_RUN, queued after Q5 AgentOps. Do not relax actualW2 requirement.

## Stage II — Q5 exact AgentOps passed; long qualification active

q5-down-i10-agentops-v1/run mtp-serve-run-20261204-185331: job0/lease0, actual I10 PID302428/ELF7a1b restored healthy/authenticated. Both arms use serving cde8b7ee, canonical production Python9a591/f682, same I10 split/KV/reserves/context, only STRATA_GFX906_Q5_DOWN_LDS=0/1. Parser tests-pass110.702999→110.007093s; tokenizer138.528602→137.835842s; runconfig90.393492→90.098454s. Sum339.625092405→337.941389267s, −0.495753%, one O/T, not a broad speed confidence interval.

Both3/3, no argument errors, exact application trajectory/final source, usage/cache/MTP counts. Each arm24 native requests; tasks emit9034 tokens and accept4029/4945 drafts. Root independently checked all838 archived files, actual production Python/ELF/flags, initial failing/final passing tests, no test-runner checkout mutation, source hashes, DONE/naturalQUIT and actual runtime. Archive3718475B SHA cfdcf95cedc6e62a2d586c3c697e370f93b6b94e17ee2dd6d91685f5644a9b21; summary90c02ef8dbfa2048ba2d49ccecb642bc1d9c2c8cfaf97a60685da400b6ac30d8; root analysis597f3f67ddd184bfb756ac9061929dfe9ab8b433816d123815f68a8d9fcb9e80. This is additional actual task evidence, separate from one-shot C04 which remains wrong41/43.

q5-down-i10-long-v1: fresh48-file source archive53222B SHA3472239d9704e3b70ea40b2668b138bbe7b137fdfb7033da8f3afad41c2350fb, manifest7fc06eaba91467a7b3905b8dd7756d07f5b43ca1b40198a10364c8b4fa2fbce8. Actual completed model/state/AgentOps summaries and restored receipts are pinned locally and remotely. Native gen/oracle/resource observer AST-identical to qualified I10 long runner, with one actual ELF identity check. Root transfer/preflight PASS; one launch PID306873/run mtp-serve-run-20261204-190949.26 requests,10 semantic oracles, cold10K/64K/128K/256K and cached4096/512/405/141/32/remount32; require exact original I10 signatures. No393K or sustained256K claim. Current status RUNNING, promotion not yet allowed.

## Stage II — ragged driver contract failure preserved; v4 executable regression

v3/run mtp-serve-run-20261204-190811 failed before native model launch: driver retained assert source[:4095]==checks.input_ids() after the fixture had been correctly repaired. This is a stale harness assertion, not memory/OOM, model quality or W2 evidence. job1/lease1; production I10 restored healthy/authenticated. Archive71218B/65files SHA0d341750d4cbb72e07e35d07a90b3808db13ed50fab4fa2dc1d36aab21474d2f. Keep v3 frozen source and failure untouched.

v4 factors the actual driver input validation and executes it on the original pinned I06 fixture on NC. Checks original6144/source hash/case, repaired4095 immutable payload, exact final96 assistant IDs, and rejects the old truncated-prefix interpretation. Host replay reproduces the old assertion failure and accepts the repaired driver.74 positive/60 negative host checks; same native/runtime/checks/wire/prompt/sampling as v3. Source46files/archive59888B SHA4ceb3410911c0100dd096705b2880079f556aeb638d2c1518e94903b0c6d4860, manifeste8434c31cb548d2a3ce40fd831f196e860d2db3f94fb8bb5266dee457ba4d47b. Prepared NC-only/NOT_RUN, queued after long Q5; actual W2 requirement remains.

Public BLAS workspace next hypothesis: v7 Gemm has an external32MiB workspace, but active LoopRows on owners1–3 separately creates a handle on the same stream. Source review found host pointer mode, compatible HIP math shim, safe reverse owner/borrower destruction order. Potential extra3×32MiB is a hypothesis, not an observed saving. One bounded interleaved F16 dense/F32 mixer/LoRA component is being prepared before engine changes.

## I11 candidate — exact Q5 down LDS fully qualified, integration

q5-down-i10-long-v1/run mtp-serve-run-20261204-190949 завершён job0/lease0. All26 inputs/output tokens/finish/resume/read_n/MTP/cap exact against actual original I10 records; all10 semantic oracles independently decoded and rechecked. Original UD expert bytes/HC194/raw FP32 slider/T2/LoopCD0/MTPW2, production split10/23/36/KV32768/15887slots/reserves1600/2300 preserved. Actual working context262144, configured393216; no full393K or sustained256K claim. Restored production I10 actual PID313122/ELF7a1b, healthy/authenticated.

Cold PP:10K22807.4ms,64K102346.9ms,128K200285.2ms,256K407213.0ms (~643.75tok/s). Cached append TTFT4096/512/405/141/32:15452.705/4457.424/3953.839/2480.485/1115.701ms; remount32:1361.708ms. These are qualification observations, not a paired prefill speed comparison. Sampled VRAM max per GPU [13594669056,14883192832,14210875392,14141669376]B at1s interval; not a transient peak bound.

Long archive110203B/81files SHA a0c2132097295bd5d75c2210929dac368caba43398cc36168fe5e63cc223bffd; summary3285b8c122c854a0c628a0a4e8b01f3adaf33c18d4ee545ef5b0acb9b3180314; root analysis9f7a8c755b54942c5480023616de205ab7d9ff615e8f7ee72813ca09b757b515. Root checked all81 files, raw reference identity, token decode/oracles, runtime dispatch and actual ordinary ELF.

Integration includes only the byte-identical qualified3-file patch: optional actual-weight component target/probe and gfx906 Q5 down LDS dispatch. The runtime flag remains default-off; intended I11 production config adds only STRATA_GFX906_Q5_DOWN_LDS=1. New math, quantization, expert layout, parser and fullcache policy are not introduced. Qualified serving ELF cde8b7ee142ca4199cec6aaa6b759f052c0ee06fd61bd12c57595eb0602f7735; kernelbf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1. Fresh canonical main build must reproduce both byte-for-byte before deployment.

Observed gain remains scoped: fixed493-token native ABBA TG10583.9→10500.55ms (−0.7875%), actual three-task tests-pass339.625092→337.941389s (−0.49575%, one O/T), all application trajectories/source exact. One-shot C04 stays wrong41/43; no task-quality gain is claimed there. Fullcache and handle-sharing branches remain experimental and are not in I11.

## I11 production закреплён; следующий baseline для Stage II

Runtime/main106f68056a346317171255017654553bfa9218c9, canonical treea6a59cc33e3fa595966d5b725f81b884ddc4a875,5094 files. Fresh CPU-only build18.697394s reproduced qualified ELF cde8b7ee142ca4199cec6aaa6b759f052c0ee06fd61bd12c57595eb0602f7735 and kernelbf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1 bit-for-bit. Build receiptcf835379707506a028b98b409e37f0e61c0e5aa137016c9be12221db46b9ddd3; source receiptab031491b414e3bef722366124a20daf814e333f54c1a30815d3d2a39d98ff18. First detached CPU launcher failed to parse before any build; failure/source/log preserved, corrected v2 completed both builds under existing GPU lock. No model experiment overlapped build.

Only config delta STRATA_GFX906_Q5_DOWN_LDS=1; all successful prior flags, original checkpoint/experts/HC/FP32 slider, MTP/context/placement/reserves and canonical Python preserved. Config SHA50b5c30d22cc1402c55d09c7c32d1510f6e676b0d34dfdbb6574cac29d02b8b8; selected Compose6c7704df2d9b3be8092405410cd7ced55753dfe1dd6688e0a43eaf80c1008d46; qualification6e3dd808f1528d89db02faa83d9ceee3c09bf6c2b20c0fa7f166adc7f136b6ac. Qualification bundle6875b473c6fb137663ce3e0f877c656527ecfa493fa860c4615395798aaf751a binds all actual completed model/state/AgentOps/long raw inputs, run paths and sources.

Deploy receipt deploy-i11-106f6805-20261204T165144Z, production-i11-deploy.exit0. Actual root re-read /proc ELF PID334004=cde8, sole KFD owner, healthy. Authenticated text/oldalias/401/context393216/budget naturalDONE/counttokens69(old66) PASS. Runtime T2/4owners6visits/MTPW2, Q5/Q6/BF16/directUD/equalprefix/mixer/noPCIestaging and15887 slots confirmed. Rollback compose.yaml.before-ud-i11-106f6805-20261204T165145Z restores I10. Production archive215663B/24files SHAd55de51ffa1d705d775888971420b83f17427db7d5775b98dd6f5fbc6cac8cde, all files root verified. I11 remains runtime baseline across later documentation-only commits.

## Stage II — shared BLAS handle component and ragged coverage actually completed

blas-loop-handle-sharing-v1/run mtp-serve-run-20261204-193724, job0/lease0, restored I10 before subsequent cutover. GPU2 ABBA separate/shared/shared/separate,24 interleaved chains/192 GEMMs, real F16 dense and F32 LoopRows geometry141/512 with synthetic operands. All outputs bitwise, finite/canaries/input immutability/park and changed workspace rebind passed. Separate L create/destroy costs/returns33,554,432B each; shared L costs0B. Same stream/HOST pointer/atomics0 checked. First cold BLAS warm retained37,748,736B; subsequent arms warm deltas0. No speed, model-memory, universal-library-bound or256K claim. Root independently recomputed memory and all50 archive files:51571B/SHA6a6223ba2108e3e9bf62d33ab70c64b6e1b93f4af2bb2e239737ae9c2b0c9019, root analysis3144abde083068edee872dfd58225c5b89c1b0b9f39636ff895af18e48b121f3. Component build6.030536s, actual ELFe0d9fa435db1749f4ea3b4736a5a478e482e86e17ae5b68bd05f71edc47dcffa. Candidate v8 is a non-owning handle on active owners1–3 only, default-off/borrowed serial T2/public workspace path; require lifetime/error/rebind/state checks before any model saving claim.

fullcache-workspace-i10-ragged-api-v4/run mtp-serve-run-20261204-194443, job0/lease0, original v7 ELF4829/workspace1/refill2/aux1/order1. Actual two uncached complete-dialogue PP4095,16 generated tokens each (deliberately truncated output, not quality task),7/7 MTP each, same outputs. Actual native W1calls128/W2calls960, zero CPU misses, no VRAM eviction, all56,177,459,200 original expert bytes audited at initial/postcapture/final;3 refills and3 quiescent READY/DONE physical snapshots. Cold process-VRAM growth[10854400,41594880,41013248,49893376]B; repeat[8192,0,8192,0]B, repeatHIPfree unchanged. Owner1 minimum physical free73,023,488B. Do not claim zero-growth/sustained/256K/production admission. Observed PP18279.8/16653.2ms, not a paired speed test. Archive110642B/77files SHA997e594524bb18947a60aec9bf18515aa55021da54ecd4bd35b8cc36d0a563c7; root analysisd01f6f91b119fbb9bccb14377dca2ff3445add467baff0428f1c31fc373b9cb0. Root replayed actual driver, protocol, fdinfo and raw phase checks. Earlier v1/v2/v3 failures remain unchanged.

Root review corrections are not engine failures: an initial manual preflight passed decoded JSON instead of a fixture path, before start; corrected call passed. Component verifier normalized integer JSON keys before equality. Ragged root verifier initially invented strict zero repeat growth; removed that unsupported criterion and preserved the observed8KiB deltas and explicit unproven sustained bound. No frozen harness or raw receipt was rewritten.

## Stage II — admission and donor GU frontier, source/size only

Root re-ran saved144-tensor/96-GU header calculations and checked actual v7 closed_old_caches log plus current generate/expert_cache source. Original fullcache still fails the existing admission formula by[572.5,2086,1049.5,1055]MiB at that epoch. Owned PP price was already excluded. Primary clamp and sized-slots are intersecting caps, not double reserve subtraction; actual later stage_room has drafter=false. Moving accounting later debits free and remaining reserve equally and cannot eliminate this deficit. Any exact future-allocation policy must be explicit/new/default-off; preserving numeric CLI1600/2300 alone does not prove the old contract.

Official Unsloth pinned f5d175de2cf7f720d45d6064019a81fcf056e986 IQ2 headers:11,024,519B successfully parsed headers, tensor payload0B,206/exact range receipts. GU IQ2_XXS layers0,1,2,7,8,9,10,11; other40 IQ2_S. Keeping all original UD down/nonexperts and substituting all donor GU gives expert payload49,230,643,200B (45.849609375GiB), saving6625MiB; current-split paper admission surpluses[1127.5,64,388,282.5]MiB. This is not physical fit or quality evidence. Keeping all original core16–31 GU fails owner1 by1548.5MiB/owner2 by312MiB; keeping only coreIQ4 layers16–18 fails owner1 by948.5MiB. Exact BF16/F16-to-IQ2 conversion recipe/input hash is unavailable; no quant transplant/download/weight mutation performed. Evidence fullcache-phase-controller-i10-v1-support/fullcache-v7-admission-contract.md SHA5ef2d8bb0ae5ce042504fc6f94fca3437a0f338b8aaffc32181d9bb5c033730d; header inventory754ffa5b8060f0cdea94e40b8d42eb43002a2022aa0489ac3023704faa181a8a.

Next: qualify v8 shared handle on the new I11 baseline, measure actual model memory, then long/fullcache AgentOps and explicit admission policy only if the physical/quality gates support it. Full residency alone has not yet improved three-task time over partial-resident production; continue optimizing real PP→decode/task cost, not cache-hit percentage.

## Stage II — v8 shared handle: actual model state and memory PASS

Fullcache v8 build completed CPU-only in the pinned HIP image: ordinary ELF
61d6823c157434c0b3f79efec6825a20a060b4e99187b5d622b4ea58895081be;
kernel archive bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1
is bit-identical to production I11. The sole incremental mechanism is a non-owning
Gemm BLAS handle in active borrowed LoopRows owners1–3, same owner stream, HOST
scalars, atomics0 and checked park/rebind/release lifetime. Original arithmetic,
Q5 I11 dispatch and original expert bytes are preserved.

fullcache-loop-handle-i11-state-v1 / mtp-serve-run-20261204-200742:
job0/lease0, H0/H1 8 requests each, both same v8 ELF with Q5=1/publicworkspace1.
Root reconstructed raw phase/protocol, original PP4 lineage, canonical committed
states, physical fdinfo and both runtime evidence records. Seven noncancel requests
per arm, 56 owner records and14 tail records are exact; STOP4096/recovery/live32/equal
remount included. Native Q5 LDS appears in actual captures on both arms.
All24,576 original experts /56,177,459,200 bytes audited; zero native misses/evictions
at18 quiescent physical samples. H1 startup emitted exactly3 checked non-owning
shared-handle records; H0 emitted none.

HIP free gain at every matched boundary: [0,33554432,33554432,33554432]B —96MiB total.
Physical resident reduction at READY [0,33574912,33562624,33550336]B; final
[-20480,33570816,33558528,33546240]B. Small allocator noise is reported, not hidden
behind an invented exact physical-byte equality gate. Minimum physical free
H0=[934146048,71987200,1165475840,1057538048]B,
H1=[934125568,105558016,1199034368,1091084288]B.
This proves bounded model memory savings, not a universal lazy-allocation reserve,
full256K/sustained fit, performance gain or production admission.

Archive211518B/73 verified files:
652ba5682ecf9545d9e9649862830ab079e477fbed92ea7ffabdb42f6f19e654.
Summary6ec6cd244be151c69b31eaa809df7de8879b2698d15cfd3256dff470bbd59f4f.
Root analysis90f824362d7a600a79d749deac3b17d6afb2895640197ee7e89d2cf19581d34d.
Verifier A/verify_fullcache_loop_handle_i11_state_v1.py, raw A/*-state-v1-raw.
I11 restored and actual /proc ELF independently checked at PID346131.

### Current bounded long-context run and recovery point

fullcache-loop-handle-i11-long-v2, PID353984,
P/mtp-serve-run-20261204-202435; do not duplicate while running.
Same v8 ELF, Q5/publicworkspace/shared/order/refill2/aux1, unchanged26-request
long fixture and10 JSON oracles, original payload audits and27 READY/DONE physical
snapshots. logical393216/working262144/KV20480/split13,25,37/credits4, laboratory
policy_admission0; this is not a new AgentOps qualification or permanent admission.
Input102982B/33files SHA719ec79307ea7ec92a97e2a0737ddc9c8664767da00cd29a9340caded73d0377,
manifest a2125872d4c3a171d9a4be27dd4a999f2296fa26eb3336d41fb8475f2941dfff.
Before lease, all driver dependencies import and actual completed v8 state gate
pins are rechecked. No build/extraction/compression on MI50 during this GPU run.

V1 packaging failed before native launch: order_checks depended on omitted
checks.py/layout-pins.json. Preserved job1/lease1 at run202138, I11 restored/auth
passed and actual PID351130 ELF cde8 checked. Failed archive105717B/47files
3e9056d38fd7679583d1ce5870a1d55b79695538dad620e6de0b36718772b9f2.
V2 copies both unchanged dependencies and imports driver before lease.
A separate pre-freeze host replay found old I11 rows lack hash_enabled/raw protocol
exports; final host check honestly validates26 input/resume metadata and10 JSON
oracles only, not fabricated raw protocol/physical evidence.

### Next discriminator: immutable pinned backing of expert tails

Root reviewed the existing refill path: mmap gate/up/down → private pageable blob
→ cache pinned staging → blocking H2D, per expert. Early overlap owners0–2 alone has
only225–236ms conditional ideal ceiling under measured service times because owner3
still needs702–718ms after final PP/MTP consumers. It is not a reason to add another
scheduler before removing the repeated copies.

New copy-only component uses512 actual original experts,128 contiguous physical
slots per owner, bytes [278528000,309657600,278528000,322764800], total1,189,478,400B.
A preserves both existing CPU copies and per-expert blocking H2D. B gathers once to
immutable pinned storage then uses one blocking H2D per owner. Actual LLC is read
and each owner span must exceed4×LLC. Four aux16–31 owners, one ABBA, initial pin/
gather separately reported, full D2H/canaries/untouched prefix/original-range SHA
outside timing. No new quantization or full checkpoint download.

Frozen NC package A/ud-tail-backing-i11-component-v1, not yet built/run:
43417B/24files SHA bab908da33f965fdf1c7bf6652a16316d7bf3ef453e8adf56d186eeadffdcbcc;
manifest0a77399285497d6196b0846aa1a12bcdea13d9cdfbe2481de24cb7f2158ef4df.
Compiler is the existing pinned HIP7.14 image; build CPU-only after long lease.
Full maximum backing would be11,053,900,800B (~10.295GiB), not all52.32GiB experts.
All4819 legal suffix mappings were checked from actual inventory; full11GB pin,
real model gain and admission remain untested. Real upstream PCIe is3×8 per GPU,
despite4×16 leaf links. Component measured copy wall must not be renamed PCIe bandwidth.

## Stage II — исходный fullcache на 256K и pinned backing: подтверждённые результаты

### Fullcache v8: bounded 256K gate завершён

fullcache-loop-handle-i11-long-v2 / mtp-serve-run-20261204-202435:
job0/lease0, восстановлен production I11, authenticated smoke PASS.
Root перепроверил все26 raw requests,10/10 JSON-oracles, input/resume metadata,
MTP, физический order/masks и27 READY/DONE fdinfo snapshots. Все26 outputs и MTP
counts также совпали с ранее завершённым partial-resident I11 long gate.

На initial/postcapture/final boundaries подтверждены все24,576 исходных эксперта,
56,177,459,200B. Native CPU misses0, VRAM evictions0 на27 наблюдениях.
Это full physical residency на границах READY/DONE и в native decode; во время
prefill часть expert storage временно занята scratch. Не переименовывать в
непрерывную residency всех weights во всех фазах.

Cold PP:10K23895.9ms,64K99512.2ms,128K192818.5ms,256K388969.7ms
(256K≈673.94tokens/s). Cached append TTFT:
4096=16663.587924ms,512=3706.518697ms,405=3221.597442ms,
141=1888.656788ms,32=926.698570ms; remount32=1172.462189ms.
Это один arm, не controlled performance gain относительно partial I11.

Минимальный quiescent physical free по owners:
[880656384,51838976,1145393152,1037668352]B.
Owner1 после длинного контекста имеет лишь51,838,976B (~49.44MiB).
Старые105,558,016B относятся только к short state screen и не являются
универсальным резервом. HIP free minima:
[874119168,64487424,1159200768,1045823488]B.
1s observer даёт sampled peak, не гарантирует transient maximum.

Архив66 проверенных файлов, SHA256
9ab785e5eeade35db4d4b8ce44e5c5d72185763335f4149ea08a3c98eaf7122e.
Summary3175cae6cb0f0d09910d320a0404cd11f37be989c4363700554a49e4b2c2387c.
Root analysisf5f524c5bebf2febd29b6081870bc5ee2b0e45f45d9ad97d6c99044ff6d2a763,
verifier A/verify_fullcache_loop_handle_i11_long_v2.py.
Не квалифицированы full393K, sustained256K, universal lazy-allocation bound,
production admission или новая AgentOps задача. Policy admission остаётся lab0.

### Pinned backing: реальный copy-only discriminator PASS

ud-tail-backing-i11-component-v1 / mtp-serve-run-20261204-204333:
job0/lease0, source/byte/guard checks PASS, I11 restored/auth; root независимо
проверил actual /proc/364905/exe = production cde8b7ee.

Порядок ABBA, same original1,189,478,400B на4owners:
[143.993545,49.580349,49.565662,141.335409]ms.
Средний host wall142.664477→49.5730055ms (−65.2520329%, −93.0914715ms).
Оба B быстрее обоих A. Суммировать owner times как общий wall нельзя.

A: три исходных mmap role ranges → private pageable blob → cache-style pinned
staging → blocking H2D для каждого из128 экспертов/owner.
B: immutable backing собран один раз, затем один blocking H2D/owner.
Первая pin/gather вынесена из steady timing и измерена отдельно.
Полный D2H, source SHA before/after и24 suffix/untouched-prefix/guard checks
вне timing прошли. Each owner span>=4×actual CPU LLC.

В A owner0–3 mean source_host_ms=[36.8482,46.5032,44.1736,51.0232],
staging_host_ms=[24.1667,32.0756,31.3648,36.8742].
В B обе повторные host copies отсутствуют; HIP call wall
[42.6755,47.1518,42.5979,48.9791]ms. Это API host wall, не чистая PCIe bandwidth.
Initial all-owners allocation/gather wall1501.543053ms.
Pin cost и startup нельзя списывать из результата: механизм окупается повторным
использованием и дополнительно занимает host RAM.

Build9.039234s, CPU-only pinned HIP7.14 image, ELF
e0417280fff7a2f222c3f9cf1a8b4098e83535d8b3325bf2e1ca7f1df1bdfcee.
Archive57546B/54verified files:
4490e19f7df77787f7e416e4f11ce65690199ee28ab24d5a7db3ca0637ec0652.
Summaryf3b9305422179fc8f5bc352c231e9622e49ae9030db5bd422d52485a11a873de.
Root analysisb5996495019fdc8bfdd0539f2ba5c8798d37bdd1ecb7d17be082cb2bd64e3312,
A/verify_ud_tail_backing_i11_component_v1.py, raw A/*component-v1-raw.

Это bounded1.189GB, не full11GB pin и не ускорение всей задачи.
Следующий проверяемый шаг: полный immutable backing максимальных whole-slot
tails11,053,900,800B, strict suffix bounds и сохранение существующих
host/stager/GPU drain → park/canaries → refill → publish barriers.
Никаких early publications или лишнего scheduler; оригинальные bytes и
адреса expert cache остаются неизменны.

### Доноры и следующий memory discriminator

Root независимо прочитал pinned NInfer e6260205932df6a8606533b01c4d5de102e5af19
и Capy a26d0ce5bd826db2fc8000b09576c361dabce467:
stable pinned encoded plane +offsets и direct pinned expert delivery поддерживают
механизм backing. Чужие tok/s на наш стенд не переносились. NInfer DFlash2 требует
отдельного draft/vocab/hidden контракта, не поддерживает pipeline stages и в
описанном пути выбирается вместо MTP; это не готовый переключатель для нашего
4owner LOOP/MTP/INT8KV.
Шесть нужных source files, pin receipts и README сохранены в
A/donor-tail-backing-i11-review-v1; временные полные API tree listings удалены.

Следующий memory review нашёл большой QSA idx_pooled F32 allocation под весь
logical393216 уже на short context. Potential stable virtual backing/high-water
может дать память на short/256K, но не на полном393K и не отменяет future admission.
Текущий VmmRange на HIP не реализован. Сначала bounded public HIP VMM
attribute/reserve/map/remap/readback capability probe; source-only PREPARED,
GPU/build NOT_RUN. Unsupported надо честно зафиксировать без runtime порта.

Production остаётся квалифицированным I11. Финальный новый Drive archive
не загружен: локальный execution environment недоступен, официальный upload
требует local file path. Повторная проверка exec/apply_patch также вернула
No usable execution environment is available; файлы надёжно сохранены наNC/MI50,
goal вmain. Не подменять это публичной выгрузкой или заявлением об успешной загрузке.

## Stage II — public HIP VMM: capability и pooled-storage/graph discriminator

hip-vmm-capability-i11-v1 / mtp-serve-run-20261204-205313: job0/lease0,
I11 restored/auth/actual PID371528 ELF cde8.
GPU1 PCI0000:08:00.0/gfx906/HIP71460850 сообщил capability1 и minimum granule4096.
Две4096-byte allocations, полные byte checks, stable unmap/release/remap и checked
cleanup PASS. Это8KiB requested, но HIP free вернул4MiB после cleanup; before→after
остаток153,092,096B ещё не отделял ordinary runtime warmup от VMM-specific cost.
Не называть4KiB API granule реальной ценой физического allocation.

Build4.374830s, ELF0375fece99a5a2267469ac81b27be5de278e7aa351872f83e9c7523a9d069808.
Archive866016B/82files SHA1514eb368963145d76ec60734fac486a8283dd97b3bca156fc234ad258dfb127.
Root56d77f1a10153560b09efeae2a73abc2d37c70c542023448de24359e214e1f17,
A/verify_hip_vmm_capability_i11_v1.py.

Следующий root component hip-vmm-pooled-memory-i11-v1 /run210335:
job0/lease0, I11 restored. Пять synthetic pools соответствуют original owner1
idx_pooled geometry:50332672B/state, пять states, full logical393216.
До baseline прогреты ordinary large malloc/memset/H2D/D2H/kernel/graph paths;
первый VMM setup теперь добавил лишь16,384B actual process-resident VRAM.
Таким образом153MB прежнего cold probe нельзя приписывать самому VMM.

Один candidate graph захвачен при6K, затем без recapture replay на256K и393216
после отображения новых2MiB-aligned ranges. 32 full-prefix byte/guard checks,
16 zeroed-new-range checks,4 graph-output checks,9 drained memory epochs PASS.
Каждый epoch содержит HIP free, sysfs и два совпавших own-process DRM fdinfo reads.
Ни evictions, ни debugfs, ни native model/math execution.

Actual resident charge synthetic five separate full pools262279168B.
Candidate:
-6K10620928B, saving251658240B (~240MiB);
-256K178462720B, saving83816448B (~79.934MiB);
-393216262348800B, overhead69632B.
После candidate cleanup осталось69632B runtime bookkeeping относительно
virtual-reserved baseline; plain cleanup residual0.

В actual engine pooled payload вырезан из более крупных state arenas, поэтому
изолированные malloc savings не являются engine savings.
Raw carved payload минус запрошенный VMM backing при256K =73405440B (~70.005MiB);
при393216 =−10480640B из-за округления. Context capacity не сокращается.
Будущий runtime потребует mapped-extent reset/zero, high-water с uncommitted W1/W2,
snapshot/restore/STOP checks и отдельный exact state/memory gate. Текущий HIP
VmmRange всё ещё stub; компонент не включает автоматически engine-wide VMM.

Build5.378633s, ELF313c8c3955dcf3d6c85215d76dfe8b2a98167353babb7d446b7a8097ae51a4a2.
Frozen input18103B/17files SHA1b4e2e36b64dc5efdd6675a9576b8c51086c64a5bef934835fa119fd28221fd6,
manifestf7575080c532fb94516364b896bfa783905ab80c84b2f46c16ef7796f7041843.
Archive30122B/43files SHA75b833a62bbfc7edd09fa0c764d3f7bed16db6674034b08ee3aa26e2a9ad1840.
Summary887c61b4ca8cf1e440f8ad1e96122617caf09872543c2f98f7c25716e8ba946d.
Root analysise1a4178935ec4f559f9d6a053f99e836879758f5535b3ca72f806d6c9a009dc1,
A/verify_hip_vmm_pooled_memory_i11_v1.py.

Приоритет: full maximum-tail pinned backing v9 source integration поверх v8.
Это наиболее прямой путь проверить перенос−65% copy-only wall в реальные PP/TTFT.
Параллельно source review native dense per-allocation rounding может дать
постоянную экономию памяти: текущие68.86MB/owner1 из NVIDIA-derived estimator
не считаются доказанным MI50 saving. Сначала actual allocator discriminator.


## Stage II — v9 immutable pinned backing: модель, состояние и память

Root froze v9 поверх v8, исходные UD routed tensors byte-for-byte.
STRATA_UD_FULLCACHE_PINNED_BACKING default0, строгие0/1.
В варианте1 каждый GPU-owner получает immutable pinned copy только максимального
заимствуемого хвоста. Общий host payload11,053,900,800B /4819experts.
Startup напрямую собирает оригинальные blobs в эти buffers; hot refill делает
один blocking H2D suffix/owner, без повторного source-copy и staging.
Маски/credits, drain, fences, park canaries, публикация mappings и final original
audit сохранены. Никакой копии payload в дополнительной HBM.

CPU-only build86.510s: actual ELF
b298f89104584921b102add814ef9ce9362a63e441489e113572682f45e04722.
Kernel library bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1
побитово совпадает с I11. Source15 overlay files / source-manifest
20af297b66d61fd8955ab9058fa3f5ab474a5713e68b8c7eaaf6a06bdc83a037.
Frozen full-patch a42da52842c4d8e7cbe5fdbdbbaf5d9de6fdb8061d3fabe125d86ae67ef4bdcd.
Build receipt35cc57132dcd4d1886c3ced1ffc40f405ad19dcf783b97672fb024fe327821e2.
Source receipt6681268b7f70b4681d91f8cc9dc10cc998a01cb9ad683803d14ce595e368ec70.
Первый shipping остановился на SHA embedded builder string, до build/GPU.
Raw-byte stdin retry прошёл; verified archive не перезаписывался.
Failure receipt A/fullcache-pinned-backing-i11-v9-transfer-failure.json.
Это ошибка переноса скрипта, не model/runtime failure.

fullcache-pinned-backing-i11-state-v1 /run212507: job0/lease0.
P0/P1 same ELF и fixed Q5/publicworkspace/sharedBLAS/order/refill2/AUX1.
16/16requests,14 noncancel states,56 owner records/14tailrecords exact с original
PP4 lineage и между arms. Cold6144, W1, STOP после4096PP, recovery, snapshot prime,
live32, detour, equal remount. Ни CPU expert misses, ни physical eviction.
Initial/postcapture/final independent original audits всех24,576experts /
56,177,459,200B прошли. Четыре pinned buffers освобождены после final audit.

18 quiescent physical snapshots. HIPfree во всех9 matched epochs и на всех4GPU
совпадает точно; физические DRM/system differences лишь десяткиKiB.
Minimum short-state physical free:
P0 [934129664,105574400,1199022080,1091100672]B;
P1 [934199296,105570304,1199042560,1091096576]B.
Pinned не отнял заметной HBM в этом gate; это не гарантия для всех lazy allocations.
VmLck вырос ровно на11,053,907,968B, requested payload+7168B rounding.
Минимум sampled MemAvailable P1=102,496,026,624B; SwapFree неизменен.
Первичная pin+gather цена зафиксирована отдельно от hot requests.

Диагностический refill9.421GB наблюдался около901–957→443ms,
append32 suffix1.254GB111.709→49.186ms. Это state/observer run, не timing qualification.
Следующий frozen native ABBA отключает state hashing и concurrent resource sampler,
оставляя controller safety и quiescent physical ledger. Inputs11×4 одинаковы;
все outputs/MTP/cache reads должны совпасть, положительный speed delta не является
условием integrity PASS.

State archive224942B/76files:
b8b342fdf2a506fde5ba012429c0720a0549feb710769248d943d7856b60ef13.
Summary c10d99d8a3678de6cda3da19daf2d2259d73ca03e83440a97e86fdbb4753c00e.
Root replay1ea6859a0e931de2f0db43ca9d1035d1ff1690f62481e714f72b8606e6edda1c,
A/verify_fullcache_pinned_backing_i11_state_v1.py.
Restored actualI11 PID392496/ELF cde8, health/auth/unauth rejection PASS.
V9 ещё не production admission, не новый256K/sustained и не AgentOps result.

## Stage II — actual NativeDense allocation price на MI50

Source audit owner1 L13..24:75 permanent matrices,54Q6_K+21Q8_0,
635,781,120B =606.328125MiB, every request256B-aligned, zero arena padding.
Отдельно scratch6912B и late-free foreignPLE27,852,800B.
RTX-derived estimator для75allocs704,643,072B противonearena637,534,208B:
64MiB estimated difference, а не доказательство для MI50.

Actual pack index93,560B получен read-only с MI50 и независимо проверен:
f5cdf71dc369cbf128a4babca32e6a9342365d75e2afbc944c91a6c90acfa651.
Все75 native shapes совпали с shape-only canonical metadata и original GGUF types.
A/original-ud-hc194-index-verified.txt /
A/native-dense-packing-i11-actual-pack-review.json.
Ни модель, ни quant payload при component не читались/не менялись.

Root до freeze исправил error cleanup: failed HIP API защёлкивается; после
неоднозначного failed free/drain повторного free/drain нет, resources quarantine
до process exit. Success-path allocation/layout/copy неизменны.
Host actual layout95assertions/8reject plain+ASan/UBSan и6positive/23negative
receipt checks PASS. Original prepared package сохранён отдельно.

native-dense-packing-i11-component-v1 /run213538: job0/lease0.
Fresh AB и BA на actual GPU1/0000:08:00.0/gfx906; ordinary64MiB copy/memset warmup.
300 complete matrix readbacks/600 embedded boundaries,4 scratch checks,
14drained physical snapshots,2308raw records root replay PASS.
No eviction, payload полностью физически resident в каждом live sample.
Synthetic contents соответствуют точным original allocation sizes/order.
HIP71460850, pinned image bccb7ee7, no graph/custom compute kernel.

Fresh-process normalized A−B:
process-resident65,019,904B, sysfs65,019,904B, HIPfree65,011,712B.
Within-process differences: AB60,817,408B; BA65,011,712B.
Старые раздельные allocations оставляют около4.2MB runtime BO; residual сохранён
в отчёте, не принудительно обнулён. Наблюдаемая экономия около58–62MiB зависит
от предшествующего allocator state. Это сильный discriminator для runtime arena,
но пока не доказанный engine memory gain и тем более не ускорение decode.

Build5.779s, ELF
a24d20bc7d9885ff73b6cefc0872c63d8ed7b3c25a7097a929599c6a48b65a3f.
Frozen component manifest276386f5446b345b6e6b802617431f0dc18df3f562a819f8d62fd23452cb4f6c,
root probe f600412b83a2c48fac5563bc63889250a3331d375f53db8c3b95af92fb5fbc72.
Archive167670B/81files
21e20b9ab19863a3c1e94dc92a072cb4c3f90851cb97a263ec23cbe03e1ef210.
Summary8abab18828defc03f82c54c78122635314c2e53a32908863cc7490bd977a5cbc.
Root ec4517b3104b22baccd6ba636f2c35b8f50314986c35185fa45284d99b9ed771,
A/verify_native_dense_packing_i11_component_v1.py.

Next: stable NativeDense arena с explicit owner/non-owning views, foreignPLE
оставить separately owned для существующего late-free. Не перемещать arena после
capture, не free interior pointers; optional Q8-packed/HC paths и failed-init
требуют явной обработки. До сравнения памяти фиксировать cache geometry/map,
иначе allocator saving сам изменит placement/арифметику.
LoRA/workspace/mixer tensors уже объединены в owner-local allocation: повторное
объединение этой области — пустая гипотеза, actual source audit продолжается.


## Stage II — pinned refill: чистый native ABBA и следующий discriminator

fullcache-pinned-backing-i11-abba-v1 /run213727 завершён job0/lease0.
Один v9 ELF b298f891, только PINNED_BACKING0/1, порядокP0/P1/P1/P0.
44/44 native requests; outputs, tokens, MTP, resume/read_n/cache signatures
совпадают во всех четырёх arms. Concurrent sampler и state hashing выключены,
защитные controller diagnostics и quiescent physical ledger сохранены.

Средние двух повторов каждого варианта:

- warm6K PP20001.800→19515.650ms (−2.43%);
- warmed6K PP18316.000→17834.750ms (−2.63%);
- append32 TTFT918.604851→850.614307ms (−7.4015%),
  wall1215.056439→1146.831965ms (−5.6149%);
- remount32 TTFT1101.361839→1033.950245ms (−6.1207%),
  wall1397.657868→1329.735392ms (−4.8597%);
- known479-token C04 TG9070.650→9069.150ms (−0.0165%, шум).
  C04 output по-прежнему тот же known41/43, не tests-pass.

Для всех PP/TTFT оба P1 меньше обоих P0, но это два повтора на arm, не
доверительный интервал для произвольной нагрузки.
Refill отдельно:1,254,348,800B114.453→49.167ms;
9,421,875,200B926.151→442.705ms. Это ускорение PP→decode перехода,
не изменение native decode arithmetic.
Во всех48 quiescent snapshots исходные24576experts физически resident,
0misses/evictions; самый тесный owner1 около105.54MB свободно.
Short floor не заменяет long51.84MB и не доказывает admission.

Archive312266B/88files
734d20c0a4141639ee2cd7160d22fdbaffb67bd8292d71b500e1e8f13ddc623e.
Root replay: A/verify_fullcache_pinned_backing_i11_abba_v1.py;
raw и анализ в одноимённых A directories.
Actual restored production cde8/healthy/auth smoke/401 подтверждён collector.

Следом запущен fullcache-pinned-short-profile-i11-v1:
same11 original requests, oneP1, rocprof7.14 attach40s before cache-prime6112,
target cache-live32. Tracer attribution разрешается только после проверки
полного GEN→DONE interval, API/kernel correlations и clock/end fence.
Profiler wall не будет называться ускорением.
Frozen input95901B SHA f4733dcbad562475b88e6f0a966e9c3c747da4fe098d2db95ef647f355b3742f.
Первая доставка отклонена до extract/lease: launcher ожидал top directory,
а frozen tar содержит плоские файлы. Тот же verified archive использован
повторно; SHA/driver/source/runtime не менялись. Failure receipt сохранён.

Source-only remaining-allocation audit independently replayed byte-exact:
adapter209views/138340352B уже один allocation; canonical391246720B,
Session425412864B, trial52315668B и verifier arenas тоже объединены.
Trial реально используется native save/rewind, удалять его нельзя.
Append32/end6144 main308252928B +owner1LoopRows9191936B приводит к whole
tail319488000B наowner1 и1.254GB по всем четырём.
257968128B main — fixed denseDQ/workspace/expert/gather/staging floor.
Новый крупный packing benchmark по этим уже объединённым buffers не оправдан.
Первый root manifest reader сравнивал SHA со всем объектом{sha256,bytes};
reader исправлен, все исходные audit файлы неизменны.
Root receipt A/persistent-allocation-audit-i11-v1-root-replay.json.
Следующий runtime memory discriminator — NativeDense arena с прежним
conservative admission estimator, отдельным late-free PLE и unchanged
fixed fullcache mapping; после него повторная physical/long qualification.


## Stage II — complete append32 profile после pinned refill

fullcache-pinned-short-profile-i11-v1 /run215722:
job0/lease0,11/11 outputs/MTP/cache exact с cleanP1, nativeQUIT0,
точечное восстановление ownership собственного rocprof attach file;
I11 actualcde8/healthy/auth/401 восстановлен.

Attach40s начат до prime6112. Warm prime имеет823 unmatched launch APIs,
поэтому его PP не объявляется полностью покрытым. Для следующего cache-live32
GEN→DONE двусторонние API/kernel correlations полны:0 unmatched launches,
0 kernels withoutAPI,0 starts beforecorrelatedAPI, все4owner покрываютPP/TG.
SDK timestamps соответствуют CLOCK_MONOTONIC по causal end fence;
перенос через MONOTONIC_RAW ошибочно сдвинул бы последнийAPI на754.602ms
за DONE. Внешнего dropped-record counterCSV нет, universalzero-loss не заявлен.

Traced append32 TTFT895.713566ms против cleanmean850.614307ms (+5.302%observer).
Traced PP891.7ms против846.55 (+5.333%); TG324.5ms против297.25 (+9.167%).
Profiler timings — attribution, не clean performance result.

GEN→firstT895.714ms:

- kernel union699.970ms, compute union699.432ms;
- any GPU engine, включая DMA,788.801ms;
- всеGPU idle106.912ms;
- kernel work одновременно выполнялся только на одном owner;
  copy overlap существует отдельно, это не CU/occupancy counter;
- BLAS1715 launches395.443ms,44.15% interval;
- один genericBF16 BSS/MT128x32x16/GSU3 kernel513 launches298.083ms;
- directUDMMQ728 launches172.707ms и остальныеMMQ40.604ms;
- dequant401 launches19.518ms,2.18%;
- LoRAproject8.902ms и finish4.745ms — здесь не главный bottleneck.

hipStreamSynchronize суммарно650.455ms перекрывается с GPU work;
только3.283ms этого ожидания совпадают с all-GPU-idle.
Нельзя назвать все650ms чистым coordination overhead.
4hipModuleLoadData занимают75.928ms и целиком лежат в all-GPU-idle.
Они предшествуют firstF16/HSS shape на каждомowner. Source-selected Prefill
и его Gemm handle живут через serve loop; bind/rebind/park их не пересоздаёт.
First-shape lazy load — гипотеза; repeatedperGENcost не доказан.

После последнегоPP доfirstT53.367ms:
DMAunion50.016ms, source-refill1,254,348,800B50.404ms.
Это уже небольшая часть текущего append32.
TG firstT→lastT323.368ms, kernelunion306.464ms,
all-GPU-idle16.904ms. Хостовые callbacks не объясняют основную цену
этого короткого decode и не оправдывают blindzero-doorbellrewrite.

Архив4,523,893B/68files
19b81e3cbd55818eb0691b3a38da3ca0eec7c6a15fd0f80c4e7138653876b950.
Root protocol verifier verify_fullcache_pinned_short_profile_i11_v1.py;
root protocol receipt5483f9a05d93d9a8ea1459f9c558b7cbeefdd518a1a0ce88764bc3c4ded0428b.
Interval analysis4fe739c18a2c048a69f9f22b00467d15742db7436574b5b19f93163174d367b0
в A/fullcache-pinned-short-profile-i11-analysis.
Reader был расширен с async-only runtime-copy correlations на наблюдаемый
blockinghipMemcpy; первоначальный rejected analysis log сохранён.
Raw traces не менялись. Scoped collector допускает64MB только для конкретного
38MB kernelCSV этогоrun; остальные файлы сохраняют30MBlimit.

### Следующий memory gate

Root самостоятельно перепроверил NativeDense source/ownership/failure paths,
повторил actualcpp mockedGPU49cases/1005assertions plain+ASan/UBSan и
два risk-specific mutants. Full18-file patch реконструирован изI11:
15v9overlayфайлов unchanged,3NativeDense additions.
Frozen input1,142,685B SHA
85c99342dba9847b95b4e1ade7e6f6a8bdf6c032f027febb6062ed9a2b6e2016;
source373784cb882316eba9ab002fc491d8ec7a6cae8371e5993104a53d42aa31240b.
CPU-onlybuild106.830s, actualELF
2d9dbbef4726847cc4dbf03176eadb32447df9039ba7db918af110fc701c8885,
kernelbf34 bit-identical I11.
R/ud-fullcache-native-dense-arena-i11-v10-source;
P/ud-fullcache-native-dense-arena-i11-v10-build.

fullcache-native-dense-arena-i11-state-v1 currently running:
sameELF N0/N1, pinned1/order1/workspace1/shared1/refill2/aux1,
samefixed24576experts/split13,25,37/KV20480, unchangedreserves.
8originalPP4/STOP/cache/remountrequests perarm и original committed-state gate.
Input118552B SHA e7baa5ddc2c8c2d38c346bdb8b06faee81fb7da3d2df5729404dbefddcd4e450,
manifest0d94fbd092381a960c65f90e70fb845f35df7dfba5fa526b85a6d6580ea2c90c.
Не путать requestedarena bytes с physicalsavings и не переносить
fixed-fullcache exactness автоматически на ordinarypartialplacement.
Следующий arithmetic discriminator — existing BF16 N4 PP kernel на
короткихT с originalHCweights; сначалаcomponent, runtimegate ещё не меняется.


## Stage II — NativeDense arena: физическая экономия в реальном движке

fullcache-native-dense-arena-i11-state-v1 /run221247 завершён job0/lease0;
I11 actualcde8, healthy, authenticated smoke и unauthenticated401 восстановлены.
Один v10 ELF2d9dbbef…, N0/N1 отличаются только
STRATA_GFX906_NATIVE_DENSE_ARENA=0/1. Оба используют pinned1, split13/25/37,
original24576 routed experts, KV20480, logical393216; reserves1600/2300
и policy_admission0 laboratory unchanged.

16/16 requests: cold6144, W1, STOP4096, recovery, prime6112, live32,
detour, equal-remount. 56owner+14tail committed-state records exact
с originalPP4 lineage и между N0/N1. Outputs/MTP noncancel exact.
18physical snapshots; original payload56,177,459,200B во всех initial/
postcapture/final audits;0CPUmisses/evictions; normal drain/PLEfree/teardown,
pinned release, no quarantine.

HIP free gain одинаков на всех9paired boundaries:
owner0 69,206,016B (66MiB), owner1/2 по65,011,712B (62MiB),
owner3 60,817,408B (58MiB); total260,046,848B (248MiB).
Actual process physical resident reduction atREADY:
70,373,376 /65,044,480 /65,040,384 /60,841,984B.
Finalowner3 отличается на4KiB. Systemphysicalfree corroborates process reduction.
Минимальный observed physicalfree:
N0 [934166528,105566208,1199038464,1091100672]B;
N1 [1004539904,170610688,1264078848,1151946752]B.

Доказано устранение padding/allocator storage cost с сохранением
fixed-placement state. Не доказаны новые256K peak/future margin,
normalallocator admission, full393K или скорость/AgentOps.
Conservative per-matrix policy pricing сохранён.
Ordinarypartialcache placement может измениться из-за нового actualfree,
поэтому exactness fixed-fullcache нельзя автоматически переносить туда.

Input118552B SHAe7baa5ddc2c8c2d38c346bdb8b06faee81fb7da3d2df5729404dbefddcd4e450.
Archive243150B/79files
35d82c5bdad762029ab83b3faf6675ee6083b0e748a3b7306ef51fa766f6ec98.
Summary94850b7545ef4a40350ca68a1484b05b8f4e1f93ede74fc5b715c7ce5609661f.
Root27b655fba567160a1b3f4ac6ede80c5aba2763eb08cf5acc77948efce7da3594.
Verifier A/verify_fullcache_native_dense_arena_i11_state_v1.py;
raw A/fullcache-native-dense-arena-i11-state-v1-raw.

### Следующий короткий prefill discriminator

Root replay подтвердил attribution всех513genericBF16 calls:
HCdown128calls123.742ms, HCinject128calls113.590ms; остальные router,
sharedscalar, GDNAB, indexer иPLE дают остаток298.083ms.
HCup — другой kernel/shape. Inject budget12.68%tracedTTFT — потолок,
не обещанное ускорение. Пользовательский target — correctAgentOps wall time.

Root-host replay existing-N4 package14positive/21negative плюс
actual-main6cases/cleanup5cases прошёл.
Первое строгое сравнение JSON rejected пять случайных/tmp CID paths;
после normalization только этих конкретных полей результаты совпали.
Raw mismatch сохранён; originalagentv1/v2 не изменялись.

MI50 extracted original12canonicalBF16 spans39,813,120B,
fixture manifest8f40c10ff9e1b4f90ecc62119e9dfe15135f3225323944d83e29e04859ee9d8d.
V1 CPU build failed beforeGPU: hipcc applied '-x hip' to existing ELF.cu.o.
Compilelog59ed7596b308b1a37bb21f5ae276a5a5bb15d8651bfe73df169790cd7d22ee3b.
No orphan container. Root frozenV2 resets language '-x none' beforeobject,
probe.cpp63a5a789… unchanged; N4object7cc1ecb0996989468e84f01593668670d83f9f938a7b6ed42e2e9e463638d23a
from existingv10libstrata_prefill.a, no devicekernel recompilation.
V2input63529B SHA283282aa9f7b8c47a62268fb7e3b63379a352ab75d7462d11125eacde3943450,
manifest a95af6fbaee9abc29b9fea577e3ab43650e22b8623e8f7a7c10798da2c4a602f.
GPU experiment/quality notyetproved. Exit3 must remain numerical,
not silently relabelled strict. Component tests only32/141/405 first;
real AgentOps includes different shortT, so subsequent source boundary
coverage1..512 is required before broad runtime selector.


## Stage II — NativeDense+pinned original fullcache до256K

fullcache-native-dense-arena-i11-long-v1 /run224016,job0/lease0.
ELF2d9dbbef/kernelbf34, originalUD/HC194/rawslider/T2/MTP,
split13/25/37,KV20480,logical393216,reserves1600/2300,
ALL_RESIDENT0, laboratory policy_admission0 сохранены.
26requests/10JSONoracles: cold10K/64K/128K/256K, append4096/512/405/141/32,
equal-remount. Root replay native protocol и actualtokenizer подтвердил
26/26 outputs и MTP signatures exact с partialI11 reference.
Original24576experts/56,177,459,200B в initial/postcapture/final payload audits,
27physical boundaries,0CPUmisses/evictions, normalpinnedrelease/teardown.
Physical residency утверждается на READY/DONE/nativeTG; PP заимствует tails.

Minquiescent physicalfree поowners:
[951037952,116862976,1210400768,1098493952]B;
HIPfree[943325184,129499136,1224212480,1106640896]B.
Сэмплированный раз в1с VRAM не доказывает transientpeak.
ColdPPms10K23433.9,64K99078.7,128K192260.7,256K388446.8
(256K674.852tok/s). AppendTTFTms4096/512/405/141/32:
16167.301/3596.006/3114.682/1816.294/859.510, remount1105.208.
Один boundedarm, не controlledperformancegain и не sustained256K/393K.
Productionadmission и AgentOps остаются отдельными нерешёнными gates.
I11cde8/healthy/authenticatedsmoke/401 восстановлен.
Archive201207B/70files
7db8056663a3a2747bfc82015f3f4ab1bc7fece3a44b51ad9eba2ac40ce6c2d4;
rootanalysis4722a819abab40b2d7d1d9d56ddd6f817d88eba4a8726e66e79d6417c208757d.
Verifier A/verify_fullcache_native_dense_arena_i11_long_v1.py.

### HC short-prefill: два реальных discriminators

1. hc-n4-short-i11-component-v2 /run223747,job0/lease0.
Existing unchangedN4object7cc1ecb0 изv10libstrata_prefill, без нового kernel.
Actual12originalBF16spans39,813,120B, sixdown/injectpairs; T32/141/405,
3syntheticRNEBF16patterns,180bitwisechecks/108graphchecks,0numerical,
288ABBA timings. ComponentELF1ccfd639, build5.416s.
Injectms0.899880→0.560840 /0.895360→0.670000 /0.897520→0.669280.
Pair(down+inject)ms1.909240→1.569200 /3.082680→2.856999 /
3.342400→3.115320 (−17.81/7.32/6.79%).
Оба candidatearmmedians ниже обоих controls; noL2evictionproof,
syntheticinputs/oneGPU, не measuredmodelTTFT/AgentOps gain.
Archive83802B/61files8cce3fce7f163ea7f8ea53b4c8b386904bea9d280b6528d728e445d2bb15fdfe;
rootdb2a4fadafe6a615134fec01c71609e9fa0df8ce4eb34212bc509a9706a154a5.

2. hc-down-inject-short-i11-component-v1 /run230024,job0/lease0,
componentnumerical3 — завершённый numerical verdict, не strictpass.
SingleN324GEMM+twoD2Dunpacks вместоoriginalN320+N4. Sameactualweights/
patterns/shapes;180checks/108graphs/288timings.90injectnumericalcases,
maxabs5.531311e−5,maxNRMSE1.458322e−6; all180downoutputs bitwiseexact.
Graph ownroute/fullword stability, canaries/immutableinputs/cleanup PASS.
Pairms1.898079→1.021000 /3.091519→2.256519 /3.347839→2.483080
(−46.21/27.01/25.83%). Includesbothunpacks; bothcandidatearms faster.
ELF39cad904,CPUbuild5.573s, no newdevicekernel. Componentjoinedweightcopy
не является runtimeweightduplicationproposal: actual96canonicalpairs
уже adjacent, но runtimepointerboundsguard обязателен.
Archive51508B/55filesc7b10f430eabe0811c2494a16357c74ad364753fd60bbc5b2094760d511f6af7;
root4df29cbd1a60bfb00785d1e6cc75fc2f784c58f23e1b8feabc20c197250f053d.
Smallinjecterror не доказывает сохранение routing/toolcalls/качества.
I11 restored; neitherHCcandidate integrated/promoted.

### Реальные shortT и scratch lifetime

AgentOps21HTTPturns →23GEN→24PPchunks:11shortchunks/1574rows,
T19×2,96,97,99,105×2,133,230,247,424. Ни32/141/405 там нет.
Поэтому broadselector нельзя квалифицировать только тремяmicroshapes.
Root replay sourcecoverage всехT1..512 подтвердил bounds,
но не GPUarithmetic. N4 all512T component nowfrozen/built/launched;
joined all512T preparing separately. Pending строки не означают completion.

Root independently replayed hc-shared-scratch-i11-audit-v1:
manifest05f705bbd26739259218f4b148c9fc943f5f938df40b707ff309b0e75b59d581,
source-check4fc602c4d374178df008bd38ca7ba492a30874d55f1a1087905c50253d15c501.
HCbodyI11/v10 identical9173B; originalindex alignment64,
96down/injectadjacentpairs6553600+81920B, bothwhole-layertrims preserveorder.
N4partial48*T canreuse deadFP32m.lo aftergr_silu; HCup readsseparatem.lo16.
Joinedtemporary1296*T canusem.gated beforegr_silu, samecs unpacks then
HCup overwritesgated. NoextraGPUweights/buffers required inprinciple.
Mustrevalidate actualspans/owner/stream/visit/carveepoch eachcall,
excludeF16/BF16x2/Q8temporary/padding/optionalexactconflicts;
neverassignborrowedpointertoownedState::scratch orcudaFreeit.
OnAPIerrorafterfirstenqueue: existingerror+drain, nofallbackoverwrite.
STOP/prefix/park/refillpublish protocol unchanged; staleparkedpointersinvalid.

OldN4prepare unreachableinserialLOOP: I11earlyreturn9853 precedes
prepare12619 (v10 10203/12969). N4flagoff/noALLOCmarkers is not
anobserved256MiBfloorfailure. No rejectedUDN4E2Egate found; older
integratedN4scope differed andBF16clonenegativeresult wasdown/up.
Plan: implementonlyafterall-shortcomponent; qualifyoncanonicalpartialI11
first, thentransferwinnerintofullcachebranch. Keep exact/numerical paths
and attribution distinct. Do notpromote extra fullcache admission changes
undercover ofHC speed.


## Stage II — all-short HC discrimination и canonical N4 runtime

N4 sweep hc-n4-short-sweep-i11-component-v1/run230302:
3072directchecks (512T×2originalinjectmatrices×3patterns) и90changed-graph,
3162/3162strict,0differentFP32words/ULP/NRMSE. Canaries, immutableinputs,
A/Astability, graph ownroute и naturalcleanup PASS. GPU2, actualoriginal
weights163840B, syntheticinputs; это не real-activation state qualification.
Archive129888B/54files SHA0a0de8aa5f7e2cb69e40c8c9388a395e2bfd3ab3bde8d738eedc46055c96b104;
rootanalysisdc8273e4eb6adca1db142b1109e6b5e11892f15f251ae538cf13bf08021f0053.

Joined sweep hc-down-inject-short-sweep-i11-component-v1/run231239:
same3162checks,2048directnumerical/2078includinggraphs; everyT1..512
hasnumericalinject. Down252149760FP32wordsstrict; inject2037166different
of3151872words, maxabs5.531311e−5/maxNRMSE1.5020399e−6.
Selfroutegraphs/immutableinputs/canaries/cleanupPASS; componentexit3 is
completed numerical verdict, outerjob0/lease0/I11restored. No timingmatrix
inthissweep, no model or quality claim. Archive271268B/53files
SHA420cda63a44ed21c492d51d51716e207abb03c724949790aa6fad4a60be4964a;
rootanalysisbc9a087dc67218fe98d756a864d7a8d387b8a3fc7b941487c6c1a9199844d934.

Canonical N4 source hc-n4-short-runtime-i11-v1: fourfiles, patch
00e921d43f916c410a5f2465fde1a8a84025dcf1722c4c8edb2c6985640dc47c.
STRATA_HC_BF16_N4_SHORT/SHORT_SHADOW defaultOFF strict0/1. New ShortState
prepared in owned attach_loop; serial run_visit only. Current m.lo is dead
after gr_silu; 48*T partialbytes fit existing320*carvedrows*4 bytes.
No retained scratchpointer, newcudaMalloc or borrowedcudaFree. Per-call
guards actualT1..512/currentcarve/owner/stream/originalBF16weightdimensions,
alignment/overflow/nonoverlap; error afterlaunch cannot fallback.
Shadow leaves original libraryresult and compares every finite FP32word.
Old owned N4 State/floor/layout unchanged. Fullcache attach_loop_borrowed
doesnot call owned attach_loop; transfer needs a separate hook and gate.

Independentreviewe6663286 sourcecheckf322d233 reproduced byroot;
hostguard/success/shadow/error tests plain+ASan/UBSan PASS, existing six
owned tests unchanged PASS. Canonical normal CPUbuild37.571s, CTest5/5,
ELFab6460d9fa7c5e4af9573b10f516d960f44965e7d91abf50105439e3bb9b53b3;
kernelbf34/N4object7cc1 unchanged. No model hardware success inferred.

State source adds only previously qualified generate diagnostic a791patch,
455f→4e886 exact. CPUbuild17.495s ELF05d857d9edbbc0825fa311585bfaae9070b81f0ab70372c203087faf26e80004.
Root source/host replay: f976c6c8/9784978e,44positive/30negative;
prior actual16replies/19PP and all15noncancelQ5-on states replayed.
Frozen state inputs509921B/62files
SHA d91daa7c3b2f44cbd6be899b100a2f624db6e4ba70db409d5b31ec87dd929868,
manifesta9bdb4cd2a148d063c85aa39a5a26a0941ba269496bf013965f77e78a9d839cb.
Actual run233017/PID463309 C0/S1/N1 started. HASH1/Q5LDS1 fixed,
16requests/arm, STOP/reset/remount/actualW1W2; every owner must show
real N4 takes. Expected1408shortcalls and shadow1035776FP32words
are preregistered requirements, NOT completed hardware results.
Next: finish actual gate/restore, then HASH0 normal C0/N1/N1/C0,
then real pathfixed AgentOps if a deterministic shortTTFT gain appears.
JoinedN324 remains separate numerical direction, no production promotion.

 
## Stage II — N4 short: actual state и обычный ABBA завершены

State hc-n4-short-i11-state-v1 /run233017, diagnostic05d857:
48requests C0/S1/N1, job0/lease0, actual I11/cde8 restored/authenticated.
Каждый arm:15noncancel outputs/protocol/MTP и60owner+15tail states exact
actual Q5-on reference; inactivePLE exceptions отсутствуют.
19PPchunks:32×2,171×3,241×6,2016×1,2048×3,4096×4.
2432HCcalls/arm, S1/N1 по1408shorttakes/all4owners; S1 проверил
1,035,776 finiteFP32words без единого отличия.
Archive730834B/125files SHA88b05b1ecd5b36febf4d18a2c3b13b4e593d2cf7a7a3c965428dc55efb7253b5;
root3b06133e39f079c1070f25ea9b9f6353c56c005c49066b909597f81e692eaacb.
Diagnostic timings не используются для speed claim.

Normal hc-n4-short-i11-model-abba-v1 /run234126:
sameELFab6460, C0/N1/N1/C0, onlySHORT0/1, Q5ON/HASH0/shadow0.
40/40 outputs/protocol/MTP exact, capture shape counts equal,
896actualshorttakes perN1; longfallback preserved. job0/lease0/cde8 restored.
Mean TTFTms:
- cold171:2772.428341→2743.458945 (−1.04491%);
- live32/reuse6112:1143.547288→1101.074258 (−3.71415%);
- remount32/reuse6112:1322.217107→1276.457427 (−3.46083%).
Для всех трёх обаcandidate samples быстрее обоихcontrols.
Corresponding live/remount HTTP-independent native wall−2.794%/−2.680%.
6K PP16909.05→16909.35ms (+0.00177%), no largePP gain.
C04 fixedwrong493tokens/229of263MTP:PP−0.958%,TG−0.10246%.
Последнее не считается decode gain или task-quality evidence.
No CI from two samples/arm, no AgentOps improvement inferred.
Archive282795B/104files SHA9567701a2722f86abdb852001c4b00237def92fb01f1a8b8c069040ec6109082;
root9fcadc2adeb75f7803a1e66af8b514de9e2a7d89d373203059d0419817b30a4f.

Fresh AgentOps hc-n4-short-i11-agentops-v1 frozen after actual prerequisites:
input345224B/78files SHAf18b5a0e985728469ace4891707d8028d3f549ef77d92d264a656d63d96e7898,
manifest0f6f1ca279334cdfc6271b29a2b8226fec23d56ac23d9d8582bed775e06585e3.
Canonical parser-hold/tokenizer-spans/runconfig-atomic, same sampling,
same productionPython9a591/f682, normalELFab6460 O/T, SHORT onlydelta.
Actual runtime admission/fixture/golden/mutant/source/protocol gates;
NC18positive46negative checks PASS. run235517/PID477122 started.
Result pending; no task speed or promotion claim at this checkpoint.

Joined HC sourceprototype hc-down-inject-short-runtime-i11-v1:
same owned serial LOOP, T1..512. Canonical load publishes checked pool span
only after success+sync. Adjacent originalBF16down320+inject4 interpreted
asN324 without copying/requantizing weights. Dead gated holds324*T outputs;
same-stream two2Dunpacks precede gr_silu/HCup; HCup overwrites scratch.
No newdeviceallocation/retainedpointer. OFF path returns beforedevicecalls.
Shadow runs original separate projections afterward, leaves original state,
checks down finite/allwords and records numericalinject errors; it cannot
qualify output-on numerical routing/MTP/AgentOps.
Actual loader + plain/ASan/UBSan lifetime/canaries/failure14modes PASS.
Source independently reviewed for canonical partialI11; no MI50build/modelrun,
no fullcache borrowedattachment qualification, no new production bits.

 
## Stage II — N4 AgentOps PASS, long gate и medium scheduling hypothesis

hc-n4-short-i11-agentops-v1 /run20261204-235517:
job0/lease0, actualI11/cde8 healthy/authenticated restored.
O/T normalab6460, Q5ON, SHORT0/1 only; originalPython9a591/f682.
Both3/3, exact applicationtrajectory, finalsource, usage/cache/MTP,
24nativeDONE/arm, 9034HTTPcompletiontokens, MTP4029/4945, zeroargumenterrors.
Fresh tests-pass seconds:
parser109.838497→109.883769; tokenizer137.848596→137.594577;
runconfig89.857342→89.818688; total337.544436→337.297034 (−0.0732947%).
Это практическиunchanged E2E, однаO/Tпара безCI. Нельзя превратить
nativeappendTTFT−3.7% в общийtaskgain. Runtime PP sum снизился на339.9ms;
TG fluctuation partly offsets it. Main gain claim remains shortTTFT ABBA.
Archive3867522B/874files SHAac4b0d41378d9f4806d77b421712a9486a573c6dae675842c4aa82f0800bd5d5;
rootanalysisd28c0e576298097a78a8890130f490517c4afb6a8bbda588f0d9725990bd2267.

N4long frozen84files/157410B c1927abebdcdf2d7ab54cd852958f1f44be96358a62e3c42a79be224f0c2b69d;
manifestac104f41174ee808819d8cc1b12aa2f6006d0a0bcdbe6df3041a0b803b857ce9.
Same26requests/10oracles/inputIDs/MTP/caps/checkpoints as actualI11long;
originalUD/HC194/sliderT2,393216logical/262144testedtarget,32768KVresident,
split10/23/36/reserves1600/2300,15887slots retained.
NODES0/HASH0/shadow0; READY/DONE27boundarysysfs snapshots only,
no continuousobserver, no peak or controlled-speed claim.
Actual PPprogress drives N4 counters; expected139chunks/18short/2304takes
must be proven by hardware, not inferred from the fixture.
Root host9positive27negative PASS; pending-AgentOps test changed only to
an explicit negative mutation so replay works after actual qualification.
Started run20261205-001425/PID489047; result pending, no I12promotion yet.

JoinedHC source patch85629cd401aee693d6fc9b0aa3acc23e44ca7a90b018911827307555e997ca6a
independent review6af329268d70b11ac8ba1daacd76e7498b5c9cca085ae953452f25f9ea9c6110
reproduced byroot. NormalCPUbuild119.509s, CTestN4 fivecasesPASS;
ELFf5a46711f5d1ed1ce9e24323af284ef301e113afb3117f5b826984ac1ef28fe6,
kernelbf34/N4object7cc1 unchanged. Buildreceiptde0fff9bee41af8a062af8790543c57639643497df4a8a3462a3d629e7125b67.
No GPUshadow/output-on qualification yet; originalpayload and partialpolicy.
First gate must keep N4SHORT0 in both C0/S1, compare originalshadow
trajectory/states and measure numericalinject differences, then evaluate
output-on quality independently. This numerical branch is not inmain/prod.

Read-only actualI11AgentOps cost audit (q5-down-i10-agentops-v1 T-arm):
23native tasklegs excludingwarm,22450prompt-readtokens,
137104.3ms PP +194527.5ms TG;8998nativegeneratedtokens.
HTTP completion usage9034 includes forced/natural-DONE accounting;
do not replace either definition silently. All21HTTPturns reused the
entire prior nonterminal prefix when there was prior history: no discovered
prefix cache loss. Larger tool payloads are new input, not recomputation.
Short<=512 requestPP28524.8ms; >512 PP108579.5ms, including4229read
16793.4ms outside the first medium selector. Eligible512-policy total
91786.1ms is only a measured opportunity budget, not predicted gain.
AuditSHA7d216c32817cdf461df55f10375ac3125379a5ef55abe13ebb77089aed76fcfa.

New cheap discrimination reuses existing cyclic PP4 scheduler:
STRATA_LOOP_PROMPT_TILE=0|512|1024, only requestedread>selectedtile and
<=configured4096; coldmedium also included, not only cachedappend.
Allocation/admission/expertplacement/context remain original4096.
Outer prompt predicate, callback/MTP consume-before-credit-release and
DONEchunk changed consistently; native verify/accepted-prefix replay keep
the original read() default. Existing next_for_visit/busy/Drain unchanged.
Candidate generate455f→59bcecea, patch3eeb7af3e4f11c19af3ace7d5f193cd2fe0e8de705c0f5cd13e369d28fb7cf4c;
sourceonly/review, nobuild/modelperformance claim.
Predecessor7dd82bfdf7cb37a2471e18977daae1d37a202cf2 APPEND_TILE:
32→2×16 was1238.90→1357.60ms (+9.58%) and firstIDchanged, no-go.
Do not repeat tinytiling. Mediumkernel efficiency/groupedMoE overhead may
still erase all overlap benefit; this needs an actual cheap discriminator.
ChangingT changes reduction/backend and can affect routing/MTP: numerical.
AfterI12 N4SHORT also applies to512tiles; measuredpolicy profit is not
automatically attributable solely to multiGPU overlap. Reject diagnostic
PREFILL_SERVE_AB in gate to retain actualfourcredits.


## I12 — qualified exact N4 short path integrated, canonical deploy pending

Original BF16 HC injection N4 now reuses call-scoped dead LoRA scratch for serial owned LOOP T1..512; no new device allocation, no expert payload change. Global default remainsoff; production opt-in planned via STRATA_HC_BF16_N4_SHORT=1. Long/borrowed/helper/unsupported cases retain existing path. Original kernel math and Q5/Q6/BF16/MMQ/mixer/prefix optimizations unchanged.

Actual state48requests: all15 noncancel outputs/60owner+15tail states per arm exact I11; shadow1,035,776 finiteFP32words exact. NormalABBA40requests sameoutputs/MTP: live32TTFT1143.547→1101.074ms(−3.714%), remount1322.217→1276.457(−3.461%);6Kunchanged. AgentOpsboth3/3 exacttrajectories/source/usage/MTP,337.544436→337.297034s(−0.0733%,essentiallyunchanged). No sustaineddecodegain claim.

Longrun20261205-001425 completejob0/lease0/I11authenticatedrestore:26requests/10oracles exactqualifiedI11; cold10K/64K/128K/256K,append4096/512/405/141/32 andremount. Actual139PPchunks/18short;17792HCcalls,2304N4takes acrossallowners,shadow0. NormalELFab6460d9fa7c5e4af9573b10f516d960f44965e7d91abf50105439e3bb9b53b3. READY/DONE27boundarysamples, no transientpeak/speed/full393K/sustained256K claim.
LongrawarchiveSHAc6de3f439f8c36fb7283c44fea435b65f8d1a00f182b980e31051f26fc88a8f9; rootanalysisSHAc327ade7d2eb3203145e2bc453b215371f792e81ce54d0da4c874d20621e5214.

Reproduction: preserved hc-n4-short-i11-{state,model-abba,agentops,long}-v1 frozen harnesses, raw archives and verify_hc_n4_short_i11_* root verifiers under NC artifacts/ud-loopfast-20261203; onMI50same experiment names plus last-run. Build from publishedtree must match alreadyqualifiedab6460; deployment must verify actual/procELF,4owners,15887slots,T2/MTP2/context393216/authAPI andN4SHORT1 before becoming baseline.


## I12 — canonical build and production cutover verified

Runtime/main0f181006b24c5aa468c2d4b3bb92f2b1a8ceb112;
treec9e9aa1f5f7d4d24315ed2b57f4d4322b591c01d.
Freshcanonical5095files verified; CPU19.4055s, fiveN4CTest casesPASS.
ELFab6460d9fa7c5e4af9573b10f516d960f44965e7d91abf50105439e3bb9b53b3
bit-identical to the fullyqualified candidate; kernelbf34 unchanged.
Onlyproductionenvdelta STRATA_HC_BF16_N4_SHORT=1; no newGPUallocation.
N4shadow off, originalUD/HC194/rawFP32slider/T2/MTP/split/context/placement unchanged.

Release /home/radneon/strata/releases/gfx906-ud-loopfast-i12-0f181006-20261203.
ConfigSHA928ac2c3db386768d375c4a6e23009f908df2c6614d1f74268dbb7acd7de74fc;
ComposeSHA0fa71c73935436e31a51cc2f3d304e10a3e3da7c7a07c55e5cd2060f6dab548b;
qualificationSHA393585c1afaf0cee106539e10fdceb8f671ffa958123a878755b94b6cfd807ac.
Deployreceipt deploy-i12-0f181006-20261204T213333Z, bothdeployexit0.
Actual/procELF, allconfigenv, healthy/authenticated/401, oldalias19tokens,
naturalDONEbudget32, token_count69vsoldpolicy66, T2/4owners6visits/MTPW2,
carry28/joined68 and fourN4SHORT_PREPARE enabled/supported1 PASS.
FinalN4take counters are emitted atQUIT; liveproduction count is not claimed.
Actualexpert slots4271/4004/3992/3620; total15887 unchanged.
Rollback compose.yaml.before-ud-i12-0f181006-20261204T213334Z restoresI11.
Archive224082B/24files SHA44fdb6e5776db13057b2b923c737897816060a7bf07334b1e4fdcfefa0b154f9,
allfilesreverified onNC. NewI12collector separatelypins restoredELF/healthy/auth.

Freshlong singlearm descriptive PP:
10K22801.9ms,64K102353.6ms,128K200309.7ms,256K407126.0ms.
TTFT live4096/512/405/141/32:
15451.595/4439.527/3930.680/2458.761/1079.404ms;
remount32=1325.957ms.
Differentlongfixture/context fromshortABBA: do not mix them into speedgain.
27READY/DONEsamples, no transientpeak or full393216qualification claim.

Next modelscreen uses original actualAgentOps encoded prompts:
cold1016, add3571(total4677,prefix1106), add2841(total4562,prefix1721).
SamecandidateELF policy0/512/1024, N4SHORT1 andQ5ON inallarms,
unchanged4096capacity/4credits andnativeMTP scheduler.
Prime reads<=512 preserve commonorigin; output/remount equality withinpolicy,
toolsemantics acrosspolicies, partialSTOP→reset→remount required.
This is a cheapreplay discriminator, not realtests-pass AgentOps evidence.
Historical32→2x16 slowdown9.58% remains negativeevidence; no tinytilingrepeat.
Root independentreview replay includes reportfilehashes separately;
review_files is metadata, no validators were relaxed.


### User scope extension — HyperLoop / checkpoint selection после текущего milestone

**Приоритет пользователя:** закончить только уже запущенный раунд medium-prefill (0/512/1024), сохранить результат, штатно закрыть lease и восстановить последний qualified production. Сразу после этого перейти к HyperLoop P11–P12 на актуальном qualified baseline (I12); не ждать full-cache admission и не запускать новые unrelated gates. Joined HC, medium-prefill followups, NativeDense/VMM и остальные эксперименты отложить. Сначала закончить HyperLoop: loader, сравнение Slider/synth/rlvr2/s1b2k T2, AgentOps и long-context qualification победителя, commit/push/deploy при подтверждённом выигрыше; иначе зафиксировать выбор Slider. P13–P15 исследовать по обоснованным результатам HyperLoop, T3 остаётся optional. Только после завершения HyperLoop milestone вернуться к остальному backlog. Selective merge (P1/P5) — после выбора checkpoint.

Источники:
- https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop/tree/30e00b4e1608aa2a80cb332aa312260f9a1537f5
- https://github.com/aiueo52/sglang-rtxpro6000/blob/6398fe0a08c790a7dc1c7151a5302976f4b05cbb/python/sglang/srt/models/qwen4_exp_looped.py
- https://github.com/aiueo52/hyperburst-rtxpro6000/blob/fa3e84655a1928a6712e8e8d8b6bccbc4daef2a6/docs/updates/2026-12-03-hyperloop.md

**P11. Loader / checkpoint RECON.** Все три presets synth/rlvr2/s1b2k: 854 F32 tensors, 69.23M params, ~264MiB каждый. Проверены HF headers: все 854 names/shapes/dtypes совпадают со Slider v3.1; отсутствуют только 9 dflash_bridges, неиспользуемых текущим target inference. loop_checkpoint.cpp пока требует их. Добавить строгую поддержку обеих схем (bridges все или ни одного для проверенного формата), не создавать фиктивные веса и не ослаблять validation остальных tensors. Проверить raw FP32 folding/alpha32/rank16, порядок операций pass/rem, workspace/mixers, router/shared/coda против donor forward; Slider regression и component parity. Скачать только adapters/configs (~793MiB), переиспользовать текущий UD/HC194/PLE/vision/MTP, NVFP4 base не нужен.

**P12. T2 checkpoint selection.** Slider v3.1 контроль, synth T2, rlvr2 T2, s1b2k T2, LoopCD0. Один актуальный ELF, одинаковые placement/KV/sampling/MTPW2/budgets/fixtures. Если full-cache пока не qualified — сравнить на последнем qualified partial baseline, затем отдельно проверить победителя в full-cache. Автор на NVFP4/Blackwell сообщает synth T2 −72% think tokens vs stock T1, coding58/60; s1b2k T2 59/60; rlvr2 T2 52/60, но VT long-context 0.975 против synth0.775/s1b2k0.750. Это не доказательство преимущества над Slider на UD. Cheap discriminator → реальные frozen AgentOps tasks + новые held-out coding/tool/multistep tasks → long-context variable tracking/retrieval/append/remount до256K у финалистов. Считать reasoning/output tokens, turns/retries/tool errors, MTP acceptance, PP/refill/TG и время до tests-pass. Разные checkpoints/CPU-GPU placement — numerical comparison, не требовать одинаковых trajectories. Не считать короткий неправильный ответ ускорением; не менять oracle/лимиты после результатов. Победитель только по качеству и воспроизводимому E2E; иначе оставить Slider. Новый router adapter требует повторной проверки demand/quality на выбранной residency.

**P13. Donor runtime / LoRA.** Сравнить SlicedLoRALinear (zero-clone output slices), grouped A/B projections, adapted GDN/router/shared fusion и pass-batched mixer/prefill с актуальными P1–P4/I6. Не повторять существующий mixer stack. Профиль → узкий gfx906 prototype → component/state/model gate. Selective merge только выбранного checkpoint, с учётом VRAM и pass-specific semantics; Blackwell kernels напрямую не переносить.

**P14. Speculation.** Проверить MTPW2 acceptance на каждом adapter; private MTP автора не опубликован. Только после baseline исследовать W3/W4/adaptive draft, cost per accepted token, rollback/graph/VRAM и AgentOps E2E; сверить с NInfer/DFlash2. Не переносить чужие acceptance/speed numbers на MI50.

**P15. T3 / KV — optional R&D после T2.** Текущий LoopPlan и loader T2-only. T3=80 logical layers; повторные passes conditioning (0,1)/(1,0), +4 QSA/+12 GDN state slots, independent per-pass state/commit/MTP/workspace, без копий expert weights. Сначала owner memory ledger и минимальный discriminator, при необходимости partial residency; не форсировать T3 при проигрыше tests-pass. RLVR2/S1B2K T3 интересны по donor quality. RHT-256 + packed MXFP4 KV — PARKED по обновлённому scope: INT8 KV сохраняем; оптимизируем его storage/capacity/lifetime без снижения precision. Не менять KV/adapter/runtime одновременно.

**P16. gfx906 Whole-block / persistent execution (второй следующий приоритет после P17).** Не очередная замена одного MMVQ. Изучить реальную ATOM Mono реализацию именно Flash-Next, перенести архитектурные принципы task/stage scheduling, fine-grained tagged dependencies, split-phase polls и reuse intermediates, а не gfx950 instructions, Quark MXFP4, FP8 KV или TP1 assumptions. Pinned donor: ROCm/ATOM@6e752ba080f8b405b7a1ab3730e94090dcac9a48, https://github.com/ROCm/ATOM/tree/6e752ba080f8b405b7a1ab3730e94090dcac9a48/atom/models/qwen38/mono (config.py, kernels/schedules.py, kernels/blocks/{gdn,hc,polls,prefetch}.py); дополнительно https://github.com/ROCm/FlyDSL/tree/547fbc2deb9e7274bf7a2408a64bff2dcc25bafe/kernels/monokernel. Donor full48 N2560/HC4/512E/K10/F640, MI355X TP1 MTP3; не готовый перенос на gfx906/T2/4owner/INT8. Использовать native HIP/wave64. Сначала реальный GDN W1/W2 block: HC read/norm→адаптированные QKV/Z/A/B→conv/recurrence→out+residual, интегрировать уже qualified selective AB/fusion результаты текущего раунда. Затем MoE и QSA/owner-segment только после доказательства полного block benefit. Не тащить новые precision/requant или менять rounding незаметно; исходный factorized FP32 path как exact oracle, numerical merge отдельный. Раздельные task queues/CTA residency, acquire/release + sequence/epoch tags, bounded waits и гарантированный progress на 60CU, без resident-grid deadlock при CPU miss/child/SDMA. Preserve existing graph fallback, independent pass states, STOP/drain/reset/remount, MTP commit/rollback. Сравнить whole block/visit, HBM traffic, useful work/overlap, real graph cost, а не количество launches. Prefetch только при измеренном reuse и без eviction. Старый profile и AMD gain не переносить численно. Цель — существенное сокращение verifier time и реального tests-pass, желательно 10%+ combined architecture improvement как stretch target, не обещание и не повод ослаблять gates.

**P17. Miss-only LOOP / device-first resident planning (первый следующий приоритет).** Fresh actual partial-I14 C04 activity: 11921.634ms traced decode, clean10450.25ms, observer+14.092%; 36032 waits. Host_GPU_plan_ready 18016 waits,1077.939ms union,595.287ms без другого compute; CPU_expert_rows_ready 18016 waits,1801.884ms union,1293.119ms без другого compute; combined sync_wait_kernel without_other_compute1466.491ms (12.30% traced wall), allGPUidle664.906ms. Не суммировать пересекающиеся стадии и не считать весь CPU miss wait устранимым. Evidence A/fullcache-phase-controller-i10-v1-support/original-ud-i14-partial-profile-analysis/{decode-analysis,wait-stage-analysis,short-analysis}.json. Historical UD C04 88.594% entry hit,29.737% all-hit callbacks, repeated owner2 visit4 wholeallhit0/305: per-group not whole-visit bypass. Перед реализацией fresh actual W1/W2/child per-layer demand/CPU job exposure; DONE expert zeros = unavailable. Изучить NInfer@09d8227db516e56cea0be3d770ed98cd2a6ebf9d https://github.com/Neroued/ninfer/tree/09d8227db516e56cea0be3d770ed98cd2a6ebf9d и ATOM Mono polls/tagged mailboxes выше. GPU строит resident grouped plan и начинает hits без host plan ack даже при partial misses, CPU получает только compact miss entries; all-hit group не вызывает expert-pool callback. Explicit ring/sequence/owner/visit/pass/group/credit/cache epoch; release-acquire publication, bounded outstanding buffers, no stale IDs/weights or ABA, CPU misses preserve exact current arithmetic, combine/order/PLE readiness/child promotion semantics. Не снимать always_publish/ALL_RESIDENT guards: выделить новый fail-closed protocol; proof of cache immutability/lifetime across outstanding windows, STOP/drain/rollback/remount, empty/all-hit/all-miss/mixed/duplicate routes, invalid epoch. Начать с actual group/visit reference+shadow, compare plan/outputs/protocol/state to canonical, then actual partial W1/W2/child execution, phased rollout. При необходимости optimize fixed-budget cost-aware co-miss placement только отдельным numerical comparison (CPU/GPU arithmetic differs), не менять router logits, weights/KV/precision/reserves. Fresh clean ABBA, actual avoided callbacks/plan waits and residual CPU critical path, real frozen+held-out AgentOps with unchanged thinking/output budgets, 256K append/remount/STOP/rollback before promotion. P16 can consume this protocol; if no real gain, preserve negative evidence, no unsafe forced promotion. Снижение 12.30% traced wait не гарантируется, ориентир 5–10% TG latency as research target depending on critical path; actual quality/E2E decides.

### User scope extension — QEngine / next I15 architecture cycle

**Новый активный scope пользователя (2026-12-05):** QEngine включён как основной дополнительный runtime-донор к ATOM/NInfer/FlyDSL. Три обязательных направления в указанном порядке; использовать существующие P4/P6, P16/P4, P6/P7, не вводить конфликтующие P18–P20. Старые приоритеты внутри исторического журнала не являются текущей очередью. Завершение предыдущего GPU-раунда/архивации не означает завершения новой цели. Если архив старого раунда ещё собирается, не разрушать его frozen receipts; новый цикл имеет собственные artifacts и final qualification. Перед любым новым lease прочитать actual production identity, текущую I15 lease/recovery, свободные ресурсы; если baseline изменился, перепривязать tests к фактически qualified release. Архив/Drive blocker не блокирует вычислительный R&D, не заявлять upload без receipt.

Pinned donor: bpx03/QEngine 1.7.1, commit e836bdde4a01b9ba957234b451ad4d9ba0a3a237, MIT. Читать конкретную ревизию, сохранять ссылки/хэши source excerpts и attribution/licence при заимствовании. Источники:
- https://github.com/bpx03/QEngine/tree/e836bdde4a01b9ba957234b451ad4d9ba0a3a237
- https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/docs/models/qwen3.8-flash-next.md
- https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/docs/advanced.md
- https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/src/flash/flash.cu
- https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/src/flash/flash_kernels.cuh
- https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine/discussions/1

QEngine Flash-Next stock TP/PP, group128 INT4/INT8, FP8 KV, CUDA warp32 и peer links — не наш gfx906 native HIP/wave64, original mixed UD/INT8 KV, 4 owners/6 visits/T2/FP32 adapters. HF discussion относится к Qwen4 35B и различным checkpoints/quant/KV/MTP на RTX3090; чужие скорости, KL и memory savings не переносить как наши. Donor benchmarks ниже — только мотиваторы. Existing GCNStrata direct resident MMQ, host-backed streamed INT8 KV (--kv-resident32768), PLE prefetch/double buffer, prefix reuse, I15 A4/AB и original sync pool сохраняются; не реализовывать повторно уже имеющиеся механизмы.

**QEngine-A (P4/P6). Miss-only prefill staging + transfer coalescing — первый приоритет.** Исследовательский рейтинг 9.5/10, не forecast. Donor Worker::pfs_plan() flash.cu:3961–4016, FLASH_PF_STAGE_SKIP / FLASH_PF_STAGE_XMB / pfs_runs: неизменяемые live resident slot pointers, только отсутствующие/неготовые host-backed groups через staging ring, contiguous spans, bounded merging smallest holes без пересечения segment boundaries. Donor reported 4096-row staging11.2→5.6GB /620→530ms (другой engine/placement), не гарантия. У нас I4 direct UD MMQ уже обслуживает resident weights, FileExpertSource io_pf_skips — также host/file prefetch, не доказательство одинаковой GPU DMA оптимизации. Сначала actual I15 PP trace и source census по owner/visit/pass/physical layer/expert/group: requested/unique/staged bytes, live GPU hits, duplicate source reads/DMA across repeated T2 core passes, contiguous extents/fragmentation, H2D/peer/CPU mmap, transfer count/size/queue waits, overlap/reuse/evictions. Не считать каждую avoided copy критическим путём. Сравнить cold10K/64K/128K/256K, cached append32/97/141/405/512/4096, PP4096 и remainder boundary с current I15. Реализовать узкий production-default-OFF exact planner: frozen map epoch и role/type/layout/offset descriptors; direct resident и staging miss runs с учётом уже существующих batch/ring slots; coalesce только legal contiguous spans, bounded extra bytes по measured bandwidth/setup cost, no unrelated bytes read; возможное повторное использование immutable staged original weights across core pass0/pass1 только если lifetime/credits действительно перекрываются и не вытесняет полезные эксперты. PLE/activation/state remain pass-specific; не переносить T1/tp assumption, не использовать borrowed range после rebind. Проверить cache generation/in-flight copy/slot ownership, producer-consumer fences, stop/drain/remount, repeated visits, mixed UD type, allhit/mixed/allmiss/duplicate/error/fallback, reference pointer/span/quant-byte parity и guard regions. Сначала реальные component DMA/compute tests, затем clean model PP+TTFT ABBA (отдельно TG), same-ELF OFF/ON с неизменными placement/reserves/context/weights. Если changing batch geometry или CPU/GPU arithmetic меняет trajectory, считать numerical и отдельно qualify quality. Цель: существенный total PP/TTFT/AgentOps gain, не просто меньше transfers. Не открывать новый P17 decode mailbox/CTA tuning. При наличии подтверждённого профита пройти canonical state/STOP, real AgentOps frozen + held-out и 256K suite, потом qualified deployment; иначе park и QEngine-B.

**QEngine-B (P16/P4). GDN projection-conv + prefill preparation fusion — второй приоритет.** Рейтинг 9/10. Donor FLASH_DNCONVF (flash.cu:5514–5550, gemv_w8_conv), FLASH_DNF (5383–5410, chunk preparation), FLASH_RQ_MB только reference pipeline stage ordering; не переносить NVIDIA mbarrier/MMA или менять quant. Donor projection+conv для m<=8 сообщает Flash-Next TP3 GPU step7.93→7.80ms; prefill DNF source comments −1.2%/−1.0% at10K/90K, not our E2E. Это другая гипотеза, чем уже PARKED P16 conv+recurrence с повторным Q/K convolution1.8x и q-only. Start latest qualified after A or I15. Отдельно profile GDN projection materialization/readback, conv front-end, chunk prep, GDN state writes, actual base/adapted visits W1/W2 и long PP. Вариант decode: exact native Q6_K / actual weight types in-projection epilogue + causal convolution/SILU; на adapted visits обязательное завершение ordered FP32 factorized Slider correction до conv/nonlinearity, separate base pass semantics; не применять conv к base projection до LoRA. При невозможности fuse на границе native projection из-за A/B dependencies рассмотреть bounded corrected-output epilogue/scheduling с actual whole-block benefit, не numerical merge по умолчанию. Вариант prefill: объединить conv, Q/K L2, alpha/beta/decay, chunk preparation с сохранением существующего recurrence algorithm и exact history/journal/commit; избегать duplicate convolution и global round trips. Проверить compiler actual ISA/rounding/FMA/XOR order (P16 v1/v2 nonzero FP32 mismatch, v3 явный first-XOR FMA), intermediate full-word equality, W1/W2/PP shapes, changed-input graph, zero/nonzero/extreme finite fixtures, original L16/L38 and actual adapted/nonadapted passes, keep0/1/2, speculative state, no extra unqualified workspace. Сохранять qualified I15 grouped A4/exact AB, FP32 Y для output LoRA, graph fallback. Не включать global QFUSE ради одного path. Измерять whole HC→projection→conv/recurrence→out/residual block и PP/TG/request wall, HBM materialization, occupancy/resource/disassembly и useful work, а не count nodes. Два механизма раздельно qualify, объединять только после подтверждения независимой ценности. При meaningful full-model benefit — canonical state/STOP, real AgentOps/256K gates и deploy. Если конкретная fusion не даёт значимого выигрыша, сохранить negative evidence; P16 persistent whole-layer/owner scheduling остаётся отдельной незавершённой архитектурой, не объявлять её опровергнутой. Не превращать B в бесконечный повтор tiny GDN kernel search; перейти к C.

**QEngine-C (P6/P7). Dynamic VRAM aliasing / phase-adaptive physical backing — третий приоритет.** Рейтинг 9/10. Donor FLASH_PFB_ALIAS / FLASH_PFB_BIG / FLASH_PF_STAGE_XMB / FLASH_SS_LEND: flash.cu:940+,2110–2137,2257–2384; docs advanced.md:199–225, KV cache tails, big-batch workspace and cache borrow/reclaim. Donor 8192 vs4096 PP on2x3090 can reuse unused physical pages and reports10K/90K gains, no material decode loss; direct scheme requires VRAM KV and compatible mode, FLASH_KV=ram disables this alias. **Наш production INT8 streamed KV нельзя считать свободным full-VRAM KV pool**: resident pages/indexer keys/pooled tables/active recurrent and speculative state have different ownership. Не алиасить live KV, mapped host backing, active prefix/snapshot or state merely because logical position is short. HIP VMM already tested physically on gfx906 I11 (goal 2693+, capability probe + pooled-storage/graph): public API supported, 4KiB API granule != physical charge, synthetic five idx pools actual saving≈240MiB at6K/80MiB at256K, carved-engine estimate≈70MiB at256K and negative full393216; not actual engine savings. src/core/vmm.cpp HIP stub, expert_cache.cpp HIP VMM disabled; use existing evidence, don't repeat basic capability probe as project. First fresh actual I15-or-new-qualified memory ledger across READY, warmed W1/W2/child, PP/append, 6K/10K/64K/128K/256K boundaries and high-water including in-flight tokens; separate requested/physical/free/allocator pages, per-owner actual stranded tails, safe reclaimable bytes and mapping cost. Prior original fullcache normal admission gap≈2024MiB not solved by isolated small saving; full residency not required. Choose actual high-value eligible pools (e.g. pooled-indexer high-water, unused KV capacity only with proof, PP workspace/temporary expert arena) and stable VA ownership plan. Implement bounded native HIP VMM pool/suballocator + phase ownership with actual hipMemAddressReserve/Create/Map/SetAccess/Unmap/Release support, correct physical granule, one backing counted once, graph pointer stability, no concurrent overlapping aliases with active reads/writes. Reserve full required virtual capacity and safe admission for physical growth, maintain normal per-owner reserves1600/2300 and original INT8 KV/context; owner transitions must drain all graphs/streams/SDMA and child/commit work, retire epochs, release borrowed slots, restore/zero/copy exact contents before publish. No stale mapping, double-free, use-after-unmap, graph capture invalidation, premature expert eviction or hidden peak; exception/OOM/STOP/rollback/remount recovery and deterministic fallback to qualified existing allocation. Prove actual memory accounting, graph replay at growing context, original/borrowed/remapped guard patterns and address lifetimes on physical gfx906, then model state and real PP/TG/refill/TTFT. Compare safe partial baseline vs candidate (same weights, if placement changes treat as numerical); report actual HBM reclaimed/extra useful slots, remap/refill tax, critical-path effect, no synthetic extrapolation. Extra PP capacity only when measured useful (e.g. larger batches reduce repeated transfer work from A), never force 8192 or fullcache for its own sake. If safe useful memory gain without worse tests-pass/context, qualify and deploy. If insufficient physical benefit or admission/latency fails, preserve original partial production and archive evidence.

**Общий execution contract нового цикла.** Один @general максимум, autonomous agent E2E research→code→test→measure. Source review + actual build/ISA + real hardware discriminator, потом clean model matched-ELF ABBA/BAAB where warranted, actual generated outputs/state/MTP/quality, real frozen and held-out AgentOps tests-pass (reasoning and completion tokens separately when available, turns/tools/retries/PP/TTFT/TG), unchanged budgets/fixtures, existing 256K native suite and relevant append/remount/STOP/commit/rollback. Для VMM проверять реальные high-water/failure paths, не выдавать boundary snapshots за peak. No full393K/sustained256K claims без отдельного proof. Каждый этап имеет reproducible receipts, negative results и явное решение; promote только qualified runtime с canonical build identity + main commit/push + verified deployment/authenticated restore/rollback. Не складывать проценты из разнородных доноров/изолированных компонентов. Новый cycle завершается после трёх направлений, последнего qualified production и актуального отчёта, а не после одного source-only RECON. D3, adaptive MTP/lookup, tagged exchanges, другие QEngine features — reference/backlog only, не новые обязательные ветки.

### User scope override — UD Dynamic 3.1 stock T1 / I15 transplant

**Это текущая обязательная цель пользователя (2026-12-05); предыдущие HyperLoop, P17→P16 и QEngine-on-T2 scopes выше — история, не активная очередь.** Остановить дальнейшие T2 experiments, сохранить source/receipts/checkpoints/rollback. Не удалять T2 implementation; не ломать его при общем kernel изменении, но не оптимизировать и не запускать отдельные T2 qualification cycles без нового запроса. T1 означает обычный serving path, не упрощённый LOOP lab и не MTP width1. Работать на актуальном I15 source/runtime, original UD-Q3_K_XL Dynamic3.1 из текущего I15 release, HC194 BF16, существующие PLE/ngram/tokenizer/template и native MTP head assets (совместимость проверить); B3 Q4_0/TigerGlass dense/routed weights не загружать. Existing draft asset path /b3/mtp не означает смену target backbone; не заменять draft/head незаметно. INT8 KV, resident32768 initial control, logical393216/YaRN1.5, working256K, original reserves1600/2300, four gfx906 wave64/60CU, no new precision reduction. T1 vs T2 — разные model trajectories и quality, не требовать bitwise equality между ними; exact oracle для оптимизаций внутри фиксированного T1.

#### T1-0. Немедленно получить фактический baseline и безопасно переключить serving

- Readback current I15 production ELF/source/config/actual native GGUF and pack manifest, original expert bytes, process/GPU lock, auth/idle. Existing I15 lease/recovery and I14 rollback remain immutable. Если T2 job активен, штатно закрыть только его и восстановить production; не убивать процессы/не удалять assets. Создать новый T1 experiment/release config, не редактировать I15 compose/immutable artifacts in-place.
- Stock route: src/program/generate.cpp около3074: loop_serving = !o.loop_adapter.empty(); удалить --loop-adapter, STRATA_LOOP_LAB unset, не использовать STRATA_LOOP_LAB=stock (это CLI serial visit runner, не production T1). Verify actual INFO 48 layers/4 stages, no LoopPlan T2/adapter/mixers/repeated states. Preserve model identity truthful: distinct T1 served name, compatible client alias only after validation; do not falsely advertise LoopT2. Snapshot/cache/disk state keyed to mode/weights/geometry; never mount T2 recurrent/KV/draft snapshots as T1, invalidate/namespace safely with rollback.
- Пересобрать env allowlist: common I15 flags с доказанным dispatch, отключить T2-only STRATA_LOOP_* settings except explicitly audited common role-view IQ gate, STRICT flags STRATA_UD_FOREIGN_PLE_KEY_LATE, STRATA_GFX906_SKIP_UNUSED_GEMM_WS, STRATA_UD_UNUSED_ROPE_TABLE, HC short policy if not admitted, STRATA_LOOP_GDN_ATTENTION_FUSED. Нельзя оставить их все ON и просто убрать adapter: source guards may reject. Не ослаблять guards. First same-I15 ELF/ordinary T1 config, split10/23/36, PP4096, MTP spec2/max-t2, pw0, static placement, unchanged precision/context/reserves; use prior T2 profile only as explicitly temporary control, measure actual admitted slots and routing. If old shared flags are not legal, isolate necessary compatibility fix and record. No GPU frequency/voltage changes.
- Fresh clean PP/TG measurements immediately: cold prefix0 at4K/16K/64K/128K/256K (configured393216; actual 384K boundary separately if safe), same existing frozen native fixtures and historical V8 tapes where compatible; warmed filesystem/model separately from startup. 256/512 output and actual 3072+ reasoning/coding intervals, short and long context TG separately; report native post-first t/s, effective full window ms, accepted/offered, commit/draft overhead, output counts, TTFT, PP, actual cache/read_n, wall, context, seed/sampling/penalty, peak/boundary HBM and RAM/PCIe. Cached append32/97/141/405/512/4096, equal prefix/remount and actual HTTP/OpenCode behavior. Baseline serial vs later pipelined comparisons, not fake T1=T2 output equivalence.
- Run the same real frozen AgentOps 3 tasks (parser-hold/tokenizer-spans/runconfig-atomic) + held-out coding/tool tasks, unchanged budgets and immutable tests; record tests-pass, correctness, reasoning/completion tokens, turns/retries/tool errors. Compare to I15 T2 quality/time independently of tok/s. T1 has different weights-in-use/semantics without adapter; quality acceptance not bitwise vs T2. If baseline T1 fails quality/safe context, diagnose and keep I15 T2 service only as rollback until qualified T1; do not resume T2 optimization.
- After actual T1 mode/state/STOP/reset/remount/native-MTP/HTTP auth and working256K gate pass, create canonical qualified T1 release/config, build readback, commit/push/deploy and verify actual ELF/model/ctx/authenticated smoke/401. Preserve I15 T2 for rollback. Continue performance R&D on qualified T1 rather than requiring 2000/100 before first rollout. Do not claim production switched until actual receipt.

#### T1-1. Reuse existing V8 ordinary inference and I1–I15 optimizations

Read the last B3 stock production measurements FIRST, not November14 old UD benchmark: local control repo ~/ai/strata-mi50-lain/artifacts/prod-bench-20261130/{README.md,summary.json,prodcheck-20261130.jsonl,http-results.jsonl}. Public repository reference https://github.com/0FL01/strata-mi50-lain/tree/main/artifacts/prod-bench-20261130 . V8 source 2dcd45be, actual ELF4836252684cba813665bc51029bdbeec21136e6afbdde89a1e5f9dedaebb8d98; git merge-base --is-ancestor 2dcd45be ef72eed8 passed. Old V8 measured B3 Q4_0 on four16GiB gfx906, INT8 KV/logical393216/YaRN1.5, native fixed greedy PP:4K748.4/16K1245.4/64K1795.3/128K1758.7/256K1901.7/3931521886.7; native26-case TG108.67 and instruct C01–C08 111.24; HTTP sampled/adapt4 4K96.1/16K84.1 TG, 125087-token PP1984.2. These are historical reference results, NOT measured current UD T1. Earlier November14 UD-Q3_K_XL 1153PP/57.3TG used different PLE/KV/runtime, not primary target. Research target ≈1400–1800PP/75–95TG then stretch ≈1800–2200PP/100–110TG; 2000/100 meaningful stretch, not guaranteed, no comparing short PP or easy native greedy to real long-context HTTP.

- Source audit actual ordinary paths and guards, preserve existing V8 changes rather than rewrite them. Recover B3 stock config *policies* on current UD only: historical PP capacity8192, --prefill-pipe3000, requested expert-cache9900 (not actual slots), four-stage pipeline, STRATA_GFX906_SCORES_LONG=1. Re-price allocations and admission before any 8192; don't blindly copy old cache count, old model path, or flags. Sweep 4096/8192 and pipe/owned/borrow with explicit physical budgets and PP+TG/short append costs. Historical docs/goals/2026-11-29-qwen38-cpu-assisted-page-major-qsa-prefill-v8-gfx906.md and docs/MULTI_GPU.md are core evidence.
- I1 1114d87b mixed-quant UD CPU/GPU native MMQ/role views, I2 795e0488 Q6 signed W2, I3 3305e9e1 BF16 dense/router/indexer W2, I4 e822ab5a direct resident UD MMQ (38/48 physical layers), I7 75756bf8 omit empty PCIe staging, I11 106f6805 Q5 down LDS: common code already present, prove actual T1 dispatch/format/width, adapt role-view admission and ordinary prefill/verify callers as necessary. Don't duplicate kernels or cherry-pick entire old T2 files. Native type and W1/W2/other admitted widths preserve original arithmetic; more than4 rows may not admit CPU role view.
- I10 6af4178b unused native allocations, I12 0f181006/I13 57a1edca short HC N4 scratch/direct: transfer mechanism, not T2 guards. Re-prove foreign PLE ownership, BLAS scratch lifetime, native RoPE/indexer use including stock MTP and prefill, no use of removed tables; ordinary Prefill::run versus serial run_visit; borrowed buffers, async pipeline, nonoverlapping stream lifetimes. Add narrow T1-specific opt-in, not guard deletion. Existing common HC path may already cover some; compare actual.
- I5 f71a4bae loop equal-prefix: retain ordinary mature prefix/snapshot implementation, port only missing exact reuse; I8 fb436c1a budget natural DONE, I9 9753c18f literal tool tags, I14 40340dd4 quoted think-end: keep frontend fixes, verify non-LOOP code branches and request budgets. I6 efc34d30 mixer stack and I15 ef72eed8 adapted GDN A4/AB LoRA are T2-only work removed in T1, do not port irrelevant rank corrections; their exact-fusion/ISA/validation techniques are donors. Original factorized state remains oracle for relevant stock math. No low-precision conversion to imitate B3.
- Restore stock multi-GPU scheduling: existing --pipeline-windows2 and --spec6 --mtp-max-t2 (capacity6 != draft width2), STRATA_PENALTY_PW2 and STRATA_KNOWN_PP4 (known-input 7–64 rows under precise admission) and --prefill-pipe. Test independent serial/pw2 at same resident map first; graph/credit/commit/rollback, coupled sampling and penalties, draft placement first/last card only if admitted. Preserve quality; check actual pipeline flag/dispatch, not assumptions. Price extra verifier arenas and MTP buffers, per-owner stage balance; changed placement/width/reduction may be numerical, qualify accordingly. Stock pipeline had proven gains on B3 but does not automatically pay on mixed UD. Do not open generic W3/W4 until measured T1 W2 cost/acceptance supports it.
- Relearn T1 routing demand on original UD and actual AgentOps/held-out prompts (no Slider/T2 traces as final placement oracle); test cost-aware split and per-owner slots, static/adaptive placement independently, no change to router logits. T2 64→48 visits removes12 extra GDN/4 QSA states and adapter/mixer work, but physical experts still52.319GiB. Re-measure actual HBM; no automatic full residency or additive projected gains. If same original bytes safely fit and E2E benefits, qualify; otherwise optimize partial residency. Prior fullcache T2 negative E2E and2024MiB admission gap are reference only, not reason to force T1 fullcache.

#### T1-2. Active donor roadmap: QEngine A → B → C, then measured whole-path optimization

The prior QEngine section remains a detailed source reference, but T2-specific requirements (repeat-pass reuse, adapted GDN LoRA, T2 lease/guards) are superseded. Re-evaluate each on ordinary T1 using latest qualified baseline. P17 decode miss-only remains PARKED; no retry of lane0/wave64/CTA-count loops under another name.

**A / P4+P6: Miss-only prefill staging + transfer coalescing.** Actual cold/append T1 profile and staging ledger first: per-layer/owner live resident hits, missing/in-flight/duplicate DMA, source layout, requested/unique/staged bytes, transfer count/size, overlap and critical waits. Use QEngine pfs_plan() to read stable resident slots directly, copy only absent groups and coalesce legal contiguous runs; bound extra bytes/fragmentation by measured cost. Reuse I4 direct UD MMQ and ordinary staging/ring/prefill pipe, no second redundant copy for existing resident path. No T2 cross-pass staging assumptions. Validate immutable weights, generation/lifetime, fences, cache/slot ownership, mixed types, allhit/mixed/allmiss/STOP/error/fallback and clean model. Measure useful PP/TTFT/AgentOps, not raw copy-count vanity. Separate small append/large cold geometry; if numerical path changes then quality gate.

**B / P16+P4: GDN projection-conv + prefill preparation fusion.** QEngine FLASH_DNCONVF/FLASH_DNF: native Q6_K/actual mixed dense type projection+causal conv/SILU epilogue, stock no LoRA corrections; prefill conv/QK normalization/decay-beta inside chunk recurrence prep, eliminate global intermediates without duplicate convolution. Compare ordinary T1 existing fused GDN and shared/router/HC paths first. Preserve FP32 accumulation, exact FMA/XOR order, recurrent/history/keep0/1/2, MTP/STOP and graph fallback. T2 whole-core/q-only failed Amdahl ceiling for that shape; not a verdict on this different mechanism. Separate actual component and whole model PP/TG evidence. FLASH_RQ_MB only mechanism reference, no gfx950/NVIDIA-specific MMA/mbarrier port. If larger whole-layer or owner-segment scheduling is justified, use ATOM/FlyDSL task/stage dependency design and native HIP/wave64 with bounded progress on60CU, no unbounded resident-grid spin deadlock. Don't call two local fused kernels persistent execution.

**C / P6+P7: Dynamic VRAM aliasing / phase-adaptive physical backing.** QEngine FLASH_PFB_ALIAS/PFB_BIG/PF_STAGE_XMB/SS_LEND. Reuse previous actual gfx906 HIP VMM capability/pooled-graph receipts (goal2693+), no repeat of source-only capability RECON. Ordinary T1 session/extra verifier/PP allocation high-water and actual free/physical/VA ownership; existing src/core/vmm.cpp HIP stub. Implement bounded native HIP VMM backing with stable VA and map/unmap/access/retirement only after drain of all graph/SDMA/child/commit users. Current INT8 streamed KV is not full VRAM pool; never borrow live rows/index/state/snapshots or pending speculative positions. Reuse proven unused capacity/scratch/elastic expert arenas, if genuinely reduces residency or enables useful PP8192+; maintain physical admission at working256K, normal reserves, no hidden peaks. Verify actual allocation accounting, graph replay, zero/remap/rollback/error/STOP, latency/refill tax and task E2E. No quantization or unsafe reserves. Candidate only promoted when real value proven.

After A/B/C, continue T1 profile-driven major hypotheses (ordinary whole-block/persistent, dense few-row MMQ, QSA/HC/GDN, expert cache/CPU fallback, MTP pipeline, prompt lookup/cost-based draft policy only if verifier economics support it). Do not open speculative width or DFlash2 just because a donor reports impressive CUDA throughput. Prior W3 serial and P17 negative evidence retained, not automatic prohibition of a materially different stock-T1 mechanism after new evidence. No T2/HyperLoop/T3 detours. User wants maximum practical PP/TG on same original UD, not three tiny tests and premature final archive. Continue until in-scope materially different strong hypotheses tested or measured bottleneck/quality/admission stops them; maintain last qualified T1 throughout.

#### Pinned donor sources and historical references

- Primary donor: own I15 ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a, actual ELF de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a; current repo source plus I1–I15 and frozen T2 component/profile/ISA/negative receipts in A. V8 2dcd45be (ancestor), old stock PP4/known rows/penalty-aware pipeline and QSA8, see docs/MULTI_GPU.md and local prod-bench-20261130.
- QEngine 1.7.1 MIT, e836bdde4a01b9ba957234b451ad4d9ba0a3a237: https://github.com/bpx03/QEngine/tree/e836bdde4a01b9ba957234b451ad4d9ba0a3a237 ; https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/docs/advanced.md ; https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/src/flash/flash.cu ; flash_kernels.cuh/flash_pfq.cuh/flash_pp.cpp, docs/models/qwen3.8-flash-next.md. A pfs_plan():3961–4016, B FLASH_DNF:5383–5410 / DNCONVF:5514–5550, C PFB_ALIAS:940+,2110–2137,2257–2384; retained HF discussion https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine/discussions/1 is not matched Flash-Next benchmark. No QEngine checkpoint download; code/dataflow only, preserve MIT attribution.
- ROCm/ATOM Mono pinned 6e752ba080f8b405b7a1ab3730e94090dcac9a48 https://github.com/ROCm/ATOM/tree/6e752ba080f8b405b7a1ab3730e94090dcac9a48/atom/models/qwen38/mono ; FlyDSL 547fbc2deb9e7274bf7a2408a64bff2dcc25bafe https://github.com/ROCm/FlyDSL/tree/547fbc2deb9e7274bf7a2408a64bff2dcc25bafe/kernels/monokernel : actual task/stage scheduling, HC/GDN, tagged dependency polls, reuse. Not direct MFMA/gfx950/MXFP4/TP1 port.
- NInfer 09d8227db516e56cea0be3d770ed98cd2a6ebf9d https://github.com/Neroued/ninfer/tree/09d8227db516e56cea0be3d770ed98cd2a6ebf9d : resident grouped work/miss metadata and speculative design. Already tested P17 full decode and negative; use only for materially new stock T1 mechanisms justified by profile.
- llama.cpp PR33584 https://github.com/ggml-org/llama.cpp/pull/33584 , merge8f50b1db9a53059029f35bb6ae0084c01cee7b0b: specialized few-row MMQ, weight reuse among verification rows, NVIDIA FP8/MMA not compatible directly. Use native Q6_K/Q8/UD and wave64 as applicable; no FP8 conversion.
- Keep existing donor source reviews (Gufo cost-based speculative policy, PolyStrata expert layout/cache, Seppia rollback, vLLM HC) as optional reference, not simultaneous new projects. Pin source revision/hash/license for any code actually used. Do not reproduce donor performance numbers as our benchmark or execute untrusted donor scripts.

#### Acceptance and execution contract

One @general max; autonomous agents perform implementation/testing E2E. First baseline now, then prioritize by real clean PP/TG and AgentOps critical path. Independently qualify each meaningful candidate at same ELF/config/weights/placement when possible, actual hardware and fresh ABBA/BAAB; preserve prior tests and original quant/precision, distinguish bit-exact optimizations from numerical placement/scheduler/width changes. Actual T1 state/STOP/reset/remount/snapshot/commit/rollback/native MTP W1/W2, long256K semantic oracle and real held-out tasks before deploy. No T2 snapshots reused. Keep quality, reasoning/completion tokens, turns/tools/retries, tests-pass and short TTFT separate from bulk PP and decode t/s. No full393K/sustained256K or hardware-counter/peak claims without measurements. Reprofile after accepted changes; isolate bottleneck, preserve losing receipts, don't count observer overhead as gain. Canonical build/source identity, main push, authenticated smoke/401/rollback for each qualified production release. New T1 lease only after real T1 deployment identity; until then restore I15 T2. Old archived T2 report is frozen history. Stop only when new scope completed or documented measured limit, not just because previous T2 task was closed. Final report includes measured PP at all context sizes, native and HTTP TG, real AgentOps vs T2 reference, actual release and raw receipts.

Работать как раньше: максимум один @general, дешёвые discriminators, измерения вместо предположений, итеративный commit/push/build/deploy только qualified изменений, rollback и текущие lease/recovery правила. KPI — правильный результат AgentOps быстрее при рабочем256K, не число закрытых P.


## I12 — medium prompt numerical screen completed, next gates separated

One normal ELF a4b93bbdf34214bcbcd4eb63f238d595e1779a56c7e660508a81bef7da6f91ad,
only STRATA_LOOP_PROMPT_TILE=0/512/1024; original UD/HC194/FP32 Slider T2,
N4 SHORT1/Q5 LDS1, 4096 capacity/4 credits, same15887slots/split10/23/36.
Run mtp-serve-run-20261205-004828, 17requests per arm/51 total.
Actual outputs, native PP/cancel/reset/remount, canonical tool parser and
per-owner N4 counters rechecked from immutable raw receipts by root.
Both job/lease exit0; actual I12 ELF/healthy/auth restored.

Descriptive single-pass TTFT ms (C0 /512 /1024):
cold1016:6306.401/6009.849/6291.283;
add3571:14336.177/17687.907/12247.066;
add2841:12018.524/14131.195/10699.450.
Policy512 additions regress23.38%/17.58%; do not promote.
Policy1024 additions improve14.57%/10.98% in this screen.
For add3571 all76tokens andMTP35/40 exact; add2841 changes101→117tokens
andMTP44/56→53/63, while the required tool call/arguments stay correct.
Task wall15931.305→13836.591 and14236.280→13121.224ms describes
these readonly native requests, not checkout→patch→tests-pass AgentOps.
Cold1016 uses identical chunk in0/1024 and its0.24% difference is noise.

Within each policy snapshot remount reuses the full prompt/read0 and
reproduces tokens/finish/MTP. All unchanged-geometry controls exact.
M512/M1024 actual STOP interrupts after512/1024 committed rows,
with no output tokens; cancellation drain ~1055.53/1010.30ms.
Hidden-state exactness/finite intermediates were not measured in this
normal-ELF screen. No ABBA/statistical/AgentOps gain/promotion claim.
Archive229541B/109files SHA
f18b4fb59cc9e9460114cc797e9eef8d36adaada4201a125d7f49b99a7ac31f6.
Root verifier: A/verify_loop_medium_pp_tiles_i12_model_screen_v1.py;
root analysis SHA 78cf7d7e4ff8512a50274f8eada1165c2524fb40eeeed2cc35ae9256d0822e37.

Next prepared medium AgentOps gate uses sameELF, tile0/1024 only,
N4/Q5ON both, unchanged canonical Python and frozen real three tasks.
Numerical classification; no exact-trajectory requirement across policies.
All tests-pass and zero tool-argument errors required. It remains
unfrozen/notrun, with no production modification.

Joined HC independent numerical candidate: diagnosticELFe0be7435,
C0/S1 shadow retaining original separate BLAS outputs, N4SHORT0 both,
Q5ON both. Root independent source/host replay34positive/27negative PASS.
Frozen58files169970B, inputSHA
bf7d10971551280d87d9507014cdd072165fa130fd5f265289c437553677118e,
manifest822f5667f16cb346128abcb1d6fdb990938d75f210f998b9771f9f19ce4eb421.
Actual readonly preflight333c1a91 passed; serialized lease PID517955,
run mtp-serve-run-20261205-005835 is still running at this checkpoint.
No output-on/quality/speed claim. A transfer-helper syntax error happened
before remote execution and was corrected; no lease or production change
occurred during that failed staging attempt.


## I12 — joined HC shadow completed; original validator failure retained

Run mtp-serve-run-20261205-005835: bothC0/S1 completed16requests and
naturalQUITexit0 on same diagnostice0be7435; N4SHORT0/Q5ON both.
The driver then failed at S1 N4 coverage accounting. Original job/lease1
and failure6ecdd277e12878aa0fa17a0d10a5fb8d4bb313d64f9edd644798d9d7adf74840
are preserved; actual I12/healthy/auth restored. No GPU rerun.

Pinned source shows successful joined call sets hcd=true; entire N4 call
is inside if(!hcd). Therefore each owner/T must satisfy
N4.calls = Joined.calls - Joined.takes, with N4 disabled/takes0/shadow0.
Actual19chunks comprise11short and8long. C0:2432N4fallback;
S1:1408joinedshorttakes+1024N4longfallback. Corrected checker rejects
unexpected N4short, missingjoinedtake, duplicateowner, wronggeometry,
missinglongcall and enabledN4. This is a validator correction, not a
relaxed runtime gate; original source and frozen harness remain unchanged.

Root independently recomputed15noncancel outputs/finish/reuse/MTP,
60owner+15tail committed fingerprints perarm, strictPLE, priorI11Q5ON
lineage, W1/W2, capture shapes, STOP/reset/remount and actualELF.
All original-output/state checks PASS after counter correction.
On realactivations:82,862,080 downFP32words bitexact and finite;
1,035,776 injectwords finite,1,007,977 bitdifferent,
maxabs0.00040435791015625, maxpercallNRMSE2.060991606400414e-6.
The model used original separateBLAS outputs in shadow. Numerical
output-on quality, AgentOps speed and productionpromotion remain false.

Archive320873B/105files SHA
e7469011468063bc953e65bbd137224d6b62004c1d3982feb4af71eed885c3d9.
Counterchecker70362bf775b220cc9d04fb9375b95186bf063df6db29bd77a29b4c2033e0d12b,
independentreplay780e98b00c2f4ad65a5a92b9e3fbd5c1b8e574ca991c93bb385f14f9ad5e0bce.
Root A/verify_hc_down_inject_short_i12_state_v1.py, resultSHA 00df770de593a5d0077417a04bdb504390cd1692fe0659af756e6cdeeca7c818.

Prepared mediumAgentOps numerical O/T remains notfrozen/notrun:
samecandidatea4b93, tile0/1024, N4/Q5ON, unchanged canonicalPython and
frozen actual three-task suite. Host8positive/14negative PASS.
Peer-backed weight component source checkpoint remains parked, unbuilt,
unrun; no capacity or PCIe latency claim.

Additional donor RECON (NC-only): HyperLoop pinnedHF30e00b4e,
SGlang6398fe0a. Actual HTTP206 headers of synth/rlvr2/s1b2k are identical:
854F32 tensors/69,232,256params,277,027,153B each fullfile.
Actual originalSlider header comparison finds exactly9missingdflashbridges,
no added keys or changed common shapes/dtypes. Payloads not downloaded,
finite payload checks/model quality NOT_RUN. Coda is32..39 per forward.
Donor default BF16folding and FP32 addition-association differ from current
runtime; do not claim cross-engine bit parity or silently change Slider math.


## Donor checkpoint import on I12 — strict loader and original FP32 payloads

Дополнительная проверяемая гипотеза для времени до tests-pass: новый adapter может
сократить корректное reasoning. Это требует собственного AgentOps сравнения на
UD/MI50; опубликованные Blackwell/NVFP4 результаты не являются нашим baseline.
Текущий production checkpoint остаётся raw Slider v3.1 на original UD/HC194.

Pinned HyperLoop HF revision30e00b4e1608aa2a80cb332aa312260f9a1537f5,
donor forward6398fe0a08c790a7dc1c7151a5302976f4b05cbb. Все synth/rlvr2/s1b2k
загружены как исходные FP32 файлы277027153B; каждый содержит854tensors,
69232256 finite FP32 values. Полные SHA:

- synth a02ea6704703c8080446519b3c664de1a2abb89fd4d1aadfa728ae5eff91cb10;
- rlvr2 e3a566dd8aaf7efbc7ecff40b66d3d79e53f61a4d9249cfcc8a679a5e31b2020;
- s1b2k 34a0980a802a7838a800783f0ef2fe5e338cb77a91e85491695cde7d5a5e1129.

MI50 assets: R/assets/hyperloop-v1/{synth,rlvr2,s1b2k}/adapter.safetensors.
NC+MI50 copies byte-identical. MI50 verification receipt a6b9837865e015ffc56fbc55f640ab712792232a0a296655f5cd4f9e3a6c990f;
Vision/Ngram/MTP/backbone/HC194 не скачивались заново и не изменялись.

Минимальный candidate меняет только src/core/loop_checkpoint.cpp:
854 обязательных tensors, затем либо ни одного bridge, либо полный legacy набор
из9. Partial bridges/unknown tensors остаются ошибкой. Нет фиктивных payloads,
нет merge/quantization и нет изменений folding. Source81f68d68cf06cab562369cdbb4cd5456a33f0776c0d7383ade6fdc87a83b87bb,
patch9c61e4d63d770d09d6ed123a1edda3a84c2baad6ba04e84c8024b1c9f78e13d9.
Реализация пока изолирована в A/hyperloop-optional-bridges-i12-v1/candidate,
в main runtime и прод не включена.

Host proof:50 probe calls =15 successes+35 correct rejects,11 полных byte
comparisons; независимый root replay прошёл ту же проверенную последовательность.
Slider863 baseline/candidate identical; Slider854 без bridges даёт тот же dump.
Три actual HyperLoop854 совпадают с baseline loader на отдельных временных тестовых
копиях с настоящими9 Slider bridges. Эти fixtures не являются рабочими моделями
и удалены. Проверены isolated unknown tensor, malformed present bridge,1/8 partial
groups, dtype/shape/offsets/duplicate/truncation, NaN/Inf в рабочих и неиспользуемых
conditioning rows, finite-input fold/B overflow и unchanged output on error.
ASan/UBSan: valid854 + partial-group reject. Legacy ignored-bridge NaN поведение
сохранено. Четыре оригинальных файла SHA-unchanged.

Отдельный root numpy/libm oracle сверил все710 vectors/210 LoRA pairs,
64326656 folded FP32 words (257314808B) каждого из4 checkpoints побитно с C++.
Это проверка исходной I12 association/layout, а не совпадение с donor runtime.
Actual synth reassociation изменяет79356/348160 gate words (maxabs7.45e-9),
540/2240 scale words (maxabs2.38e-7) и1307333/5785600 scaled-B words (maxabs3.73e-9).
Donor fast path также меняет dtype, norm/gate folding и reductions. Нельзя считать
схемную совместимость точной арифметической или quality совместимостью.
T2 indices0/0, alpha32/rank16, coda32–39 и LoopCD0 закрепляются явно;
donor launch defaults могут выбратьT3 и ожидают adapter.json, не adapter_config.json.

Отдельные CPU-only HIP builds на canonical5095-file I12 tree:

- normal ELF683129d16d46bd73aafbaa4cde42d037b46b6a48879d73fe1e96bb286b3d4a4f,
  build20.866s, source-receipt08811e4b0b2abc296b487eb085dd29fa764dc59e68c3292d9bfdfa5fd56277b0;
- state ELFb7cb71a66f2ac8143aa2ea163973d6fd6c1db5345880850e106a55deead0f869,
  build18.683s, source-receipt7024916b595d1ae7f726565b41e950cb041cddf2f948835d83a826ea43bcee40.

State variant дополнительно содержит уже проверенный diagnostic generate4e8865a7.
Оба kernel libraries bf34a0f3 и N4object7cc1ecb0 identical I12. Loader object
e8e28ec3 одинаков у normal/state и отличается от baseline3717f8d1; реальные
compile flags сохранены, fast-math не используется. compile_commands.json
покрывает только26 других entries, поэтому доказательство взято из actual
flags.make/build.make и object bytes, а не из пустого поиска по compilation DB.

Evidence: A/hyperloop-optional-bridges-i12-v1 (source/probes/root-schema-replay,
root-fold-oracle,root-metadata-audit); S/hyperloop-optional-bridges-host-review-v1
manifestf438d260; S/hyperloop-i12-compat-review-v1 metadata-only-v2-manifest1868acec;
A/hyperloop-loader-i12-build-receipts. Старый header audit использовал открытый
rglob; безопасный v2 закрывает список15 metadata files и воспроизводит прежние
schema/result byte-for-byte, не читая payloads или partial downloads.

Следующий gate: ограниченный native screen на одном state ELF с четырьмя T2
checkpoints, strict Slider lineage + отдельная numerical проверка новых моделей,
W1/W2/STOP/reset/remount/PLE. После успешного smoke — настоящие frozen AgentOps
задачи и quality/long-context gates перспективных кандидатов. GPU model run,
новый checkpoint quality, AgentOps gain и production promotion пока NOT_RUN.


## HyperLoop actual native gate — four original T2 checkpoints; real AgentOps started

Native-v2 run `mtp-serve-run-20261205-015947`, PID548442, bootcff06aea:
job0/lease0, actual I12 ELF/healthy/authenticated restore. Последовательность
Slider/synth/rlvr2/s1b2k, по16 неизменных requests, всего64. Один diagnostic
ELFb7cb71a6, original UD/HC194, raw FP32 adapters, T2/CD0/MTPW2,
split10/23/36, KV32768/logical393216, исходные reserves и15887cache slots.
N4SHORT1/shadow0 и Q5ON во всех arms; только adapter path меняется.

Root повторно сверил158 archive files, фактические READY ELF, raw GEN/RESUME/PP/
REUSED/T/DONE/STOP/QUIT, all15 noncancel outputs and canonical states per arm.
Slider точно повторил qualified N4-on02-N1 outputs/MTP и60owner+15tail records.
Новые checkpoints numerical: cross-checkpoint equality не требуется. Cold
repeats exact внутри каждого checkpoint; cache/restored output/MTP и активное
состояние exact. Foreign owners1–3 PLE metadata имеет лишь source-proved
переход из -1,-1 в последние2 actual input prefix IDs при restore. Все поля
проверены; произвольного допуска или удаления PLE/KV/recurrence нет.
Owner0 PLE вычислен из actual GEN + emitted[:-1], ple_token=-1 проверен.

Каждый arm:19 actual PP chunks,2432 HCcalls,1408 N4takes,1024fallback,
shadow0/words0. Actual W1/W2 и одинаковые Q5 graph node shapes подтверждены.
Итого240 canonical owner records+60tail records, natural QUIT0 у всех4.
Это protocol/state compatibility screen, не hidden-FP32-finiteness proof,
не AgentOps/quality, не256K qualification и не performance measurement.
Diagnostic timings исключены из speed claims.

Evidence:

- A/hyperloop-loader-i12-native-screen-v2-raw, run015947;
- archive520114B/158files SHAea864e1bb8fc4720158f4bca2d68fab4f780666438c2985b84b80742014b1a51;
- input224612B SHA7d60547634b95a622d9a08bc9fa03b56850e741f5a8969bb4b3435e87c3e8ca5;
- frozen manifest e7a41ab56d4d1db5587f5565664ab52489fef9053bb13d2c9dd7717c3a44ef73;
- root replay `hyperloop-loader-i12-native-screen-v2-root-analysis.json`, SHA4d9334b23d2ba76c2bc3b991c94c21ec5f73f15a761418682384b0d560fe2d35;
- verifier A/verify_hyperloop_native_i12_v2.py.

Первый native-v1 run015600 сохранил job1/lease1 и исходный failure846e6dbc:
до candidate load/GEN новый harness guard неверно трактовал bare Docker
`-e NAME` с отсутствующей inherited variable как присутствующее пустое значение.
Actual lease всегда передаёт такие legacy timing names. V2 исправляет только
их разбор: unset key остаётся отсутствующим; explicit-empty/present запрещены.
Original owned-environment helper уже удалял эти flags перед запуском.
13 дополнительных positive/15 negative cases плюс прежние20/19 прошли.
Движок, веса и state/quality oracle не менялись; v1 raw archive238960B
SHAfd96da03d8166278868296a97c1b8adf198cb81b40778b5517621b3ab0dcb3ad сохранён,
candidate requests0, I12 восстановлен. Raw fail не переписан в PASS.

### Next active E2E cycle

A/R/hyperloop-loader-i12-agentops-v1, PID556568, bootcff06aea, one normal ELF
683129d16d46bd73aafbaa4cde42d037b46b6a48879d73fe1e96bb286b3d4a4f.
Четыре sequential arms, original parser-hold/tokenizer-spans/runconfig-atomic:
81 frozen reference files, реальные checkout/edit/run_tests, прежние golden и
mutant qualification. Limits12turns/4096tokens/high/task900/request240/tests45,
seed1234 unchanged. Canonical I12 server9a591/frontendf682, same DONE logger and
graceful QUIT; generate/input/iterator не оборачиваются. N4/Q5ON,
mediumtile/joinedHC/fullcache/profiling выключены. Между задачами unload нет.

Host12positive/11negative, root replay PASS. В host mocks используются synthetic
task reports для проверки driver orchestration, это не model execution.
Native prerequisites заполнены только после actual root screen. Actual remote
readonly preflight34326047 PASS перед lease. Input319985B
SHA005476c49fbceffe3b20cb39f28020bd4276bfc8738418449aeb43c67e4060a8,
frozen manifest12d6cf9b9c4c2874f5d128057561b1af0059188170336aa4ec686ca6c73f3f85.
Обычный quality failure позволяет собрать остальные arms, но оставляет exit1.
Infrastructure failure останавливает цикл с completed/missing/not_run и restore.
Неуспешная задача не получает qualified tests-pass time и не считается быстрее.
Новый checkpoint не продвинут; eventual winner требует повторного сравнения и
quality/long-context gates. В pinned lease нет общего TTL; named waits sum
20492s не является строгим upper bound, task budget10800s на4arms не увеличен.

Original Drive ZIP восстановлен в A/previous-rnd-20261203, exact6340670B,
MD56cb6f7d34c9d4b89ed817c6aa14c8794,
SHA11601077f2f1dfacdaaf2dd65daa7b889cba4f77f5ddb2966cffd79d09e5206f.
1014 entries/22770648B uncompressed проверены; старые holdout/report доступны
для reuse. Это чтение прежнего архива, не подтверждение загрузки нового ZIP.


## HyperLoop: настоящее AgentOps сравнение завершено, Slider сохраняется

Run mtp-serve-run-20261205-021359: job0/lease0, четыре последовательных
checkpoints на одной normal ELF683129d1. Менялись только raw FP32 adapter path
и SHA. Original UD/HC194, T2/CD0/MTPW2, профиль, split10/23/36, KV32768,
logical393216, reserves1600/2300, N4SHORT1 и Q5ON одинаковы.
Canonical production Python и frozen three-task harness сохранены.

Все 12 задач завершились реальными patches и passing tests, без ошибок
аргументов инструментов. Сумма wall time до tests-pass:

- Slider: 337.805904s; parser110.190460, tokenizer137.720994, atomic89.894450.
- synth: 377.830061s, +11.848%; parser129.986921, tokenizer118.487172, atomic129.355968.
- rlvr2: 395.747793s, +17.152%; parser122.762777, tokenizer113.639976, atomic159.345040.
- s1b2k: 382.386082s, +13.197%; parser132.751548, tokenizer113.336805, atomic136.297729.

Это один упорядоченный screen, не ABBA и не широкая оценка качества.
Три задания — regressions реальных функций; всего5/5/6 test methods.
Нет основания объявлять доноров хуже вообще, но ускорения нашей задачи
этот screen не показал. Slider точно воспроизвёл прежний qualified I12:
полные trajectories, final source hashes, HTTP usage и cache/MTP counts
совпадают на всех трёх задачах. Его337.81s против прежних337.30s —
около0.15% различия времени при идентичной работе.

Причина проигрыша доноров здесь преимущественно поведенческая.
HTTP completion tokens:9034 /11315 /10809 /10245.
Backend PP именно трёх задач, без warmup:
136.5789 /127.7769 /150.9494 /149.5077s.
Backend TG:194.9960 /243.8908 /238.4157 /226.6761s.
Порядок во всех рядах Slider/synth/rlvr2/s1b2k.

Нативные TG aggregates, включая одинаковый однотокенный warmup:
46.14895 /46.32289 /45.34035 /45.12076 tok/s.
MTP acceptance:81.4762 /83.2792 /82.0621 /81.6014%.
Это собственные разные output trajectories, не same-token kernel comparison.
У synth чуть выше t/s и acceptance, но больше reasoning tokens и хуже
tests-pass wall. У rlvr2 atomic потребовал13 tool calls вместо8 у Slider.
Короткий C04 diagnostic с меньшим числом токенов не предсказал E2E результат.

Root независимо проверил все1642 archive files, actual running ELF,
same flags/args/Python, protected reference hashes, initial mutant failures,
actual tests receipts, final patched sources, native DONE и graceful QUIT.
Архив7516852B SHA
08c7c3a10b55ab2075e069d693655e482954f1ae6b15586076e4eaba57d3ce20.
SummarySHA8bec81998b51184ef7a825d2120e7b6e522baa2f674ded90301a0e7feff73983.
Root analysis SHA22bbd96ac3e99ce2216d3d1a125b5f73abd071818ae574af3da769785f462f60;
verifier A/verify_hyperloop_agentops_i12_v1.py.
Фактический I12 ELF/healthy/loaded/authenticated restore подтверждён
и повторно проверен перед следующим lease.

### Решение после screen

Новый checkpoint не выбран. Loader candidate остаётся лабораторным.
Нет причины оплачивать natural/256K и обратный performance порядок
для кандидатов без положительного E2E сигнала. Existing natural-v2 package
подготовлен, но не заморожен и не запущен:
A/hyperloop-loader-i12-natural-v2-v1, prepared-manifest
c136269fa97e22801a62c19a16c637edb4e0d660a42bc0673f254d90b4a81c1d.
Сабагент сообщил18 positive/9 negative host checks,32 archived turns
byte-replay; это не новый model/semantic quality result. Root не объявляет
natural8/8 или256K qualification для HyperLoop.

### Телеметрия: нулевой DONE не означает нулевые misses

В исходном native LOOP generate455f6b7a строка DONE содержит фиксированные
нулевые expert hit/lookup/tier поля. Root report сохраняет raw zeros,
но помечает hit rate unavailable. Для фактических CPU jobs и verify windows
используются отдельные STRATA_LOOP_CPU_VIEW / LOOP_FRONT / STRATA_LOOP_VERIFY.

У свежего Slider senior:277176 distinct-per-dispatch CPU expert jobs,
26319.47ms учтённого pool run; speculative child отдельно86523jobs,
8682.057ms CPU callback, uncovered drain0.424ms. Это не globally unique experts
и не взаимно исключающие wall intervals. В частности, суммировать их как
гарантированную экономию полной residency нельзя. W2:4945 окон,
187062.57ms reported verify accounting,37.82863ms/window; весь TG194999ms.
Отдельный NC source audit проверяет, как получить entry-based hits/misses
без GPU readback и новых синхронизаций; runtime ещё не изменён.

### Следующий изолированный runtime gate: medium1024

Frozen A/R/loop-medium-pp-tiles-i12-agentops-v1. Same normal ELFa4b93bbd:
O=tile0, T=tile1024, raw Slider и все I12 N4/Q5 flags одинаковы.
Одна прежняя тройка actual checkout/edit/tests на arm, прежние sampling,
limits и quality oracle. Bootstrap отличается от qualified I12 только
docstring; native input/generate/stream не обёрнуты.
Контроль сохраняет4096, кандидат выбирает1024 только для свежего остатка
1025..4096. Классификация numerical; output trajectory может измениться.

Root прочитал driver/runtime/preflight/candidate gates и изменения evidence;
host replay8positive/14negative PASS, исходный host receipt не изменился.
Input252860B SHA51db01114112ba7f820ee76ee12c83bedb695f04585f810b6c581b5f088e112f.
Frozen manifest4d8d17be654258e6b2500367932fa452cb67797962a710dbf4f82996d88341b9,
49files. Actual readonly preflight
3b811517396d78343f104efefb06a0ae4c91a8434aa6dd5c95839bc7e742bbd3.
Detached PID572838, bootcff06aea. AgentOps result пока pending.
Предыдущий narrow TTFT gain10.98–14.57% не считается уже доказанным
tests-pass gain. JoinedHC output-on и peer-backed component остаются
следующими отдельными гипотезами.

### Передача результатов

Новый Drive upload пока blocked: активная локальная среда ChatGPT недоступна.
SSH transfer смог скопировать224082B I12 production receipts в разрешённый
каталог коннектора, но Drive upload остановился до чтения файла по той же
environment unavailable причине. Создание нового Drive файла не подтверждено.
Временная transfer copy удалена после SHA проверки; исходные archives
на NC/MI50 сохранены. Это не network failure MI50 и не потеря эксперимента.

## Medium1024: AgentOps gate закрыт отрицательно, I12 сохранён

Original v1 PID572838 завершился до GPU lease: frozen bundle не включал
lease-template.sha256. Actual production I12 оставался healthy/loaded на прежнем
ELF. Сбой упаковки сохранён отдельным4949B архивом
44728039e3ab4ce0b3d9ed13c14d632d379f4958e4f7250ae46d5203160d411a.
V2 добавляет этот pinned файл и проверку local/actual source lease до lease.
Engine, driver, sampling, limits, inputs и quality oracle не изменены.
V2 input254257B SHA7b202a27c2a6783394c8333b09ba85f33c1fe91b2a493ba788f5265c527953fa;
manifest922599cb12e6eadee60391192752d8f439c56d031695e9145cb4579690373115,51files.

Run mtp-serve-run-20261205-025427, PID577413, bootcff06aea.
Both arms завершены, original job1/lease1 отражают QUALITY_FAIL,
не инфраструктурный обрыв. Same ELFa4b93bbd, только prompt tile0/1024;
N4/Q5 ON, original UD/HC194/Slider, production Python и memory admission прежние.

- O:3/3 tests-pass, суммарно337.388452566s.
  Parser109.814927, tokenizer137.658021, atomic89.915505.
- T:2/3. Parser110.228095, atomic120.104333; tokenizer tests-pass не достигнут.
  Tokenizer завершился после4turns/4tools, без вызова run_tests и без правки.
  Последний ответ finish=stop,3244 completion tokens, не4096-token exhaustion;
  его content содержит literal tool markup, но executable tool_call отсутствует.
- Tool argument error counters нулевые у обоих. Это не отменяет failure:
  текст, похожий на tool call, не является исполнимым вызовом инструмента.
- Qualified E2E gain не вычисляется. Reverse и full long gate для tile1024
  не запущены; кандидат оставлен лабораторным.

Контроль точно воспроизвёл прежний qualified I12 на всех трёх задачах:
trajectory, source hashes, usage и cache/MTP. Это исключает смену baseline
как объяснение failure кандидата. Root проверил846 archive files, actual ELF,
native DONE/QUIT, source/config/flags, неизменные81 reference files и отдельный
golden contract runconfig. Анализатор сначала исправлен под реальный формат:
final_hashes содержит только allowed_write, а make_checkout добавляет отсутствующие
golden-only files. После этого independent replay12 прежних задач PASS, новый raw
разобран без изменения результата model run.

Diagnostic aggregate, включая одинаковый warmup:
O8999 tokens /155820.2msPP /194500.8msTG /MTP4029/4945.
T9665 tokens /153025.3msPP /211336.9msTG /MTP4302/5338.
Нативные TG46.2672 и45.7327t/s описывают разные trajectories.
У5 medium-eligible requests PP51121.2→47139.9ms, но их histories уже различаются.
Ни меньший PP aggregate, ни отсутствие parse-argument errors не заменяют tests-pass.

Архив3780209B SHA5bfdd62c6af4627741aab4f802f00cb0f4210a0ab4a9652780ef5167c16f240d.
Root analysis7f5a7c8b34f5ab8b4bdd49a79c754fb969f03574abbafdbf844ecfcaecb56e43.
Verifier A/verify_loop_medium_i12_agentops_v2.py.
SummarySHA b080050c4c23f9d1803c5c2638d90e727d63ee84fd0a60f64f1cd2ea48b93e8e.
Production restored: healthy/loaded/authenticated, actualELFab6460d9.
Исходные failed receipts сохранены.

### Следующая проверяемая причина short-prefill cost

Current exact N4 kernel47c65655 использует tile LDS и две block barriers на каждую
итерацию K. ДляT32 grid всего3CTA, дляT1419CTA, дляT40521CTA. Root подготовил
short-only direct/vector kernel: CTA64, global16BF16 loads, без LDS/barriers,
тот же k=16*r+48*step+q, ordered v_fmac и тот же3-part post.
Новые grid6/27/78CTA не являются измеренным occupancy. Предположение:
уменьшить synchronization cost и расширить распределение работы, не меняя
FP32 arithmetic. GPU bitwise/component timing ещё НЕ выполнены.

S/hc-n4-direct-short-i12-component-v1/direct.cu
SHAf59e93a15dc0dd6cb4e3a89cc9b564af64752342b145ad8525c4d07e8c2931e7.
Независимый source review не нашёл mapping/arithmetics blocker.
Сравнение должно идти с actual I12 N4 object7cc1ecb0, а не с прежним медленным
BF16 BLAS injector. Same partial buffer48*T, original BF16 payload unchanged;
возможный выигрыш пока не claimed.

Joined numerical gate A/hc-down-inject-short-i12-model-screen-v1 подготовлен
с f5a ELF, C0/J1, N4/Q5 ON,17 frozen requests/arm, root review/freeze pending.
S/hc-down-f16-short-i12-component-v1 — отдельный numerical component prototype:
T32/141/405 down320x10240, original BF16 weights/inputs → guarded scaled FP16,
FP32 accumulate/output, conversions и guard host synchronization входят в timing.
Это не global FP16 serving. Direct finite-underflow fallback и pinned fixture
proof обязательны; точный input round-trip не доказывает одинаковый GEMM output.

Host-only LOOP expert-counter patch также остаётся isolated:
S/loop-expert-counter-audit-i12-v1, candidate01cfe70c, patchd0d75091.
Root повторил24 host checks, исходный receipt d16cdf13 не изменился.
Native build/GPU ещё не выполнены. Старые DONE expert zeros по-прежнему
UNAVAILABLE; использовать их как0CPUmiss нельзя.

Root дочитал REPORT_RU и остальные приоритетные документы исходного Drive
архива11601077; historical B3 результаты не переносятся на UD.
Новая попытка локального runtime снова вернула environment unavailable:
Drive upload нового архива не подтверждён. NC/MI50 originals сохранены.

## Direct short N4: аппаратный discriminator прошёл, runtime gate следующий

Component v2 run mtp-serve-run-20261205-033817, PID601336, bootcff06aea.
Job0/lease0, actual restored I12 healthy/loaded/authenticated, ELF ab6460d9.
ELF пробника8cbefb66: original production N4 object7cc1ecb0 против direct
kernel f59e93a1. Same pinned ROCm/compiler и IEEE FP32 denorm modes.
Original12 BF16 fixture files39,813,120B подтверждены SHA до/после и FNV внутри
процесса. Activations синтетические: два распределения,+0,±0.

234/234 finite/bit-exact checks,144 changed-input graph checks,288ABBA timings,
549 raw records; все3 partial sums и final output exact, down unchanged.
Нет дополнительных HBM allocations. Это не actual model-activation gate.

Среднее двух per-arm medians O/C/C/O:

- T32 injector0.562520→0.226920ms (−59.66%);
  down+inject1.559880→1.224640ms (−21.49%).
- T141 injector0.671240→0.228840ms (−65.91%);
  pair2.862280→2.400400ms (−16.14%).
- T405 injector0.669360→0.247360ms (−63.05%);
  pair3.140640→2.731240ms (−13.04%).

На каждой форме оба candidate arms быстрее обоих control arms, включая
host submit-to-completion. Проценты не переносятся на HTTP/AgentOps/decode.
Механизм: тот же GSU3/FMA/post, но direct vector reads без LDS barriers;
шире CTA distribution. Occupancy/HBM counters этим не измерены.

Raw archive54,376B/79files SHA
acdfbb9aacb0cab6793deed78e8673f97598a1c8fcc75aa22a66806a44cfb8fd.
Raw JSONL7434f8b75e80e5ef1b282f856ce84fc90b19eb2c03ca8c119e0a9ba14b455ce2.
Root verifier A/verify_hc_n4_direct_component_i12_v2.py;
analysis A/hc-n4-direct-short-i12-component-v2-root-analysis.json.
Original v1 был infrastructure failure до kernel: driver ошибочно запрещал
--name, уже переданный lease. V2 сохраняет qwen38-loop-mtp-lab-PID, используемый
штатным recovery, добавляя owner label/cid. V1 job1/lease1 и restore сохранены
в38,296B archive8f27d72b, без попытки выдать его за измерение GPU.

Runtime overlay A/hc-n4-direct-short-runtime-i12-v1 подготовлен отдельно отW:
STRATA_HC_BF16_N4_DIRECT_SHORT defaultOFF, SHORT должен бытьON.
16-byte views используют direct; допустимые невыровненные views — прежний N4.
Owned/long path не меняется, scratch по-прежнему borrowed dead m.lo.
Host8 modes PASS, включая all512 rows, shadow, direct/legacy dispatch,
launch failures и alignment fallback. Сначала тестовый weight view не имел
padding и корректно отклонялся span guard; fixture расширен, guard не ослаблен.
Source manifest f17cfb5f1a2870e1d341cd8879f35af66ad47d4cc66b664ed1d17931f5512b2e.
Следующий gate: native normal/state builds, actual short-row coverage,
same-binary TTFT ABBA и реальные AgentOps. Production не переключён.

### Отдельная причина AgentOps failure: quoted think closer

У medium T tokenizer turn4 parser принял </think> внутри Python string в
code fence за конец reasoning. Сброс tracking сделал закрывающий fence
открывающим; последующий настоящий read_file остался content. Root восстановил
witness из archived reasoning + consumed closer + content. Старый parser
точно воспроизводит archived response при5chunkings; candidate возвращает
read_file(path=tools/strata_tokenizer.py,start_line=479,max_lines=200).
Это реконструкция parsed response, не native token replay; выполнение call
и tests-pass пока не доказаны. Medium2/3 остаётся QUALITY_FAIL.

Minimal helper-only candidate frontend42790268 проверен независимым review:
17 новых+75 существующих host tests PASS. Он учитывает code context перед
closer, сохраняет legacy newline rule и function-format scope. Нового флага
для correctness fix не требуется. Literal closer перед LF/CR и EOF остаётся
известной неоднозначностью; не заявляем полную защиту для произвольного Markdown.
Sources/patch/tests: S/quoted-think-end-i12-review-v1, manifested72cbf8.
Native/model qualification pending, production frontendf68254d4 unchanged.

Scaled FP16 short-down остаётся отдельной numerical гипотезой. Быстрый CPU
scan actual6down fixtures при scale4096 дал exact round-trip5/6; уlayer0
1 из3,276,800 значений не представимо точно. Обязателен guard/fallback;
не превращать это в silent rounding. A/hc-down-f16-short-i12-weight-discriminator.json.

Для full residency готовится standalone peer-backed original UD component:
owner1 computes, cold weights physicalGPU0, native kernel/арифметика прежние.
Это capacity pooling hypothesis: не compute-helper и ещё не proof совместимости
engine cache_base/slot_offsets, normal allocator admission или AgentOps benefit.
Во время GPU эксперимента на MI50 сборки не выполнялись. Working baseline I12.

## Direct N4: actual runtime object прошёл весь short диапазон

Normal31dc2701fa5ddd161df79952b15be96944c7803c69f20026b72c0dcbcad422c9
и diagnosticf9e6e8a53823de19bb9c6bc73483ea412219fd7dc6d33916c2d17db2cd68a927
собраны CPU-only на actual canonical I12+4 source files. Kernel librarybf34
не менялась. Общий N4 object191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c.
В normal generate.cpp455f6b7a без диагностики, state использует прежний
диагностический overlay4e8865a7. Host8 runtime modes и CTest passed.

Sweep mtp-serve-run-20261205-035711, PID614952, job0/lease0:
3162 comparisons exact, all512 rows,90 changed-input graph checks, numerical0.
Actual linked runtime object проверен против original BF16 BLAS на двух
original inject weights и трёх synthetic activation patterns.76.366726s —
время correctness процесса, не serving throughput. Natural drain/cleanup,
immutable weights/canaries и actual restored I12 healthy/auth verified.
Archive118192B/61files SHA5c94f16680b078e32ea11e72cc884a9c77568791376b03206f7302b1ec3e6e44.
Raw SHAea86e2647bd5b6480060103cae3e258a64f515de0a40198ef559ecfae91ac824.
Root analysis A/hc-n4-direct-short-sweep-i12-component-v1-root-analysis.json.

Current canonical state gate A/R/hc-n4-direct-short-i12-state-v1, PID624074,
manifest a2c62adf0a6d40c0eb6a5bbafe4b09bf8cfbaf37d4dc28b623082d407a638549.
SHORT1 all; DIRECT0/1/1, SHADOW0/1/0. Original16 requests/arm, all15
noncancel output/state/MTP against qualified I12 N1, all PLE strict,
60owner15tail per arm, STOP/reset/remount/W1/W2 and natural QUIT.
Actual model PASS пока не заявлен. Перед стартом NC host18positive35negative
перепроверены root; synthetic counters помечены отдельно от actual raw.
Первый stage command остановился локально до SSH из-за отсутствующего
input archive receipt; упаковка создана, actual preflight прошёл.

P2P component A/R/peer-backed-weights-i12-component-v2 CPU build PASS,
ELFc2ba0105dc900cb86166b8f70bb5a720bdd26c0a03d05919c8ab832a1410ee2c.
Original native kernelbf34 linked unchanged. Actual fixtures находятся
R/gpu0-helper-fixtures-v1, L12 69640192B/cfb1ad83 и L24 76193792B/08d8db54;
SHA verified, downloads/requantization отсутствуют. V1 wrong path отказал
до compilation/GPU, receipts сохранены. Root также исправил restore parser:
actual loaded/idle receipt текстовый, JSON search был ошибкой.
Host13positive19negative плюс actual restore1positive3negative; это не GPU
или capacity-pooling qualification. GPU1 compute, weights GPU1 versus GPU0
— отдельный bounded discriminator, ещё не выполнен.


## Direct N4 — actual state and ordinary latency qualification

State hc-n4-direct-short-i12-state-v1/run040835 completed job0/lease0, actual I12 healthy/auth restore. Root replay156files:48requests,15noncancel output/protocol/MTP signatures and60owner+15tail fingerprints per arm exact qualified I12. S1shadow1035776 words exact; direct_takes C0/S1/N1=0/1408/1408. Archive07866e83411f513202a1812640930a1f36b47eca090146db818c0f74749a4af4.

Normal ABBA run042013 job0/lease0, same31dc ELF, SHORT/Q5 ON both, onlyDIRECT0/1;40requests exactoutputs/MTP/captures. Both candidates below both controls: live32 TTFT1103.989→1058.719ms(−4.101%),remount1277.979→1234.290ms(−3.419%),cold1712741.945→2681.012ms(−2.222%). 6KPP16908.5→16908.1ms essentiallyunchanged. Wrong one-shot C04 remainswrong493tokens; TG10496.05→10467.25ms overlap/no decodegain claim. Rawarchive244414B/108files SHA20b399aa3b85898a307c9c87bbd4cc481d391da79d17a26036dbe2d4ddbaba3d.

AgentOps C0/N1 frozen2e9a4cc7, actualstate/model prerequisite verified and remote staged; original3 checkout→patch→tests-pass tasks/limits/productionPython retained. Long26requests/10oracles/27boundary snapshots prepared, direct currentI12 long reference; actualAgentOps prerequisite pending. No production promotion until these actual gates. Reproduction: same experiment names in NC artifacts and MI50 R, root verify_hc_n4_direct_short_i12_* scripts, frozen manifests/last-run/raw archives.

Peer-weight component v2 originalkernelbf34/ELFc2ba0105 builtCPUonly, both originalL12/L24 fixtures independentlySHAverified. Outer e42a521b staged after completedABBA, no engine patch/capacityclaim. Hypothesis is storage pooling (GPU1compute/GPU0weights), distinct from rejected computehelper. A future stable mixed physical backing VA requires independent publicHIP VMM proof and localPP-loan tail; order1prefix not automaticallycold. Source/runtime remainunchanged until discriminator.


## Peer-backed original experts — correct, but direct PCIe loads are too slow

Completed A/R/peer-backed-weights-i12-component-v2, run043127 PID638348,
job0/lease0; actual I12 ELF/healthy/authenticated/idle restore verified.
Same native kernelbf34, componentELFc2ba0105. GPU1 computes original UD
L12/L24 expert fixtures from localGPU1 or physicalGPU0 HBM. Synthetic activations;
whole payloads, guards, changed-input graphs and local/peer results bit-exact.
Root independently replayed92files:380rawrecords/54parity/144timing/144kernel
records/8whole-payload checks. Both original source fixture SHA preserved.

ABBA32-rotation sweeps, event graph timings including peer PCIe loads:
L24W1oneexpert local0.0468325→peer0.771135ms per rotation, added0.7243025ms.
L24W2tenexperts/token,20unique local0.1887075→peer15.098770ms per rotation.
All tested graph cases are13.277–82.259× slower; both peer arms lose to both
local arms. No explicit copy APIs inside these intervals. Corpus exceeds L2,
but cache eviction itself was not instrumented. These are component results,
not model throughput, memory-admission or full-physical-residency proof.

Decision: reject broad direct-peer expert execution. Stable cross-device VMM
would preserve address layout, but cannot remove measured PCIe read cost.
Only very-cold routing-weighted spill or explicit peer-to-local staging remains
plausible; test actual trace costs and staging memory before engine integration.
Owner1 physical prefix is not automatically cold; keep PP loan tail local.
No model weights, engine source, production policy or reserve changed here.

Archive107727B/92files SHA34484e9e56cfe15b68653e1133e33bce23f559cd14a616e6f36ef7c9f0e297c4.
Outer manifest e42a521b6dce5b12f3c687647355b78e55d11556b1ccfeb2ce3ecbe48178d7b5.
Reproduce root A/verify_peer_weights_i12_v2.py and preserved raw receipts;
analysis A/peer-backed-weights-i12-component-v2-root-analysis.json.


## I13 — direct short HC N4 qualified; canonical deployment pending

Для T1..512 direct kernel убирает LDS staging/barriers, сохраняет исходные GSU3/FMA/post order и существующий scratch. Новая настройка STRATA_HC_BF16_N4_DIRECT_SHORT default OFF; включается только вместе с SHORT. Unaligned views сохраняют старый N4, >512 прежний путь; новых GPU allocations и изменений весов нет.

Actual component all512:3162 exact checks. State48requests/60owner+15tail fingerprints per arm, shadow1035776words exact; direct takes0/1408/1408. Normal ABBA40requests exact outputs/protocol/MTP: instruction-I01: 2741.945 -> 2681.012 ms (-2.222%); cache-live32: 1103.989 -> 1058.719 ms (-4.101%); cache-restored32: 1277.979 -> 1234.290 ms (-3.419%). Это latency measurement, не общий AgentOps speedup.

AgentOps обе3/3, одинаковые trajectories/finalsource/usage/cache/MTP: tests-pass 337.644523 -> 337.300777s (-0.102%), одна пара; общего статистического speed claim нет.

Long26requests/10oracles до262144 exact I12, actual139PPchunks/2304direct takes. 27READY/DONE boundary snapshots не являются transient peak. Logical393216/YaRN retained; full393K и sustained256K не заявлены. Normal ELF 31dc2701fa5ddd161df79952b15be96944c7803c69f20026b72c0dcbcad422c9; expert kernel bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1.

Reproduction: NC artifacts/ud-loopfast-20261203/hc-n4-direct-short-i12-{state,model-abba,agentops,long}-v1, complete raw archives and root verifiers; same names/last-run on MI50. Long archive SHA 8a01d6250183ddcad9c454cce8d6f818caa07eecf20f060195b67516b8135a05. Source published before fresh canonical build; deployment requires bit-identical qualified ELF, actual /proc ELF, health/authAPI and original T2/MTP/context policy.


## I13 — canonical deployment verified

Runtime 57a1edca514dcf140855b5dd01f7048ac966b828; tree158850a80da5546488daff23a3831a830ed56b82. Freshcanonical 5095files identical to Git archive; CPU build19.583s, eight short/directN4 CTests passed. ELF31dc2701fa5ddd161df79952b15be96944c7803c69f20026b72c0dcbcad422c9 bit-identical qualified candidate; bf34expertkernels unchanged. Only production env delta DIRECT_SHORT=1; original scratch/zero newGPUallocation. Actual deployed receipt /home/radneon/strata-rd/ud-loopfast-20261203/deploy-i13-57a1edca-20261205T020945Z; rollbackcompose.yaml.before-ud-i13-57a1edca-20261205T020945Z.

ActualELF/healthy/auth/401/alias/budget/token policy and four owners/direct prepare verified. This receipt does not count live final-at-QUIT takes. Physicalslots4271/4004/3992/3620 unchanged. OriginalUD/HC194/rawFP32Slider/T2/CD0/MTP/context retained.

Long26requests/10oracles exactI12 up to262144; logical393216 preserved, full393K and sustained256K not claimed. All139PPchunks/2304direct takes verified. 27boundaryVRAM samples are not transientpeak. Freshlong timings kept in qualification analysis; no mixed-fixture speed comparison.

Archive 827646b28ec8d8b29d6fe9f56e0058894a3b347bbe14bf4ee68eb146c7289d5c, all24files independently checked onNC. Current lease/collector are generated only from these actual deployed receipts. Direct-peer negative branch and cold-route generalization failure remain separate from this exact short-TTFT release.

Первый post-build checker после успешных compile/link/eight CTests искал N4 object в build root вместо CMakeFiles/strata_prefill.dir/src/prefill. Ошибка пути сохранена в initial-object-path-failure exits и исходном логе. Отдельный finalize_main_i13_object_path.py перепроверил canonical source, actual object/ELF hashes и все восемь результатов без повторного build/tests/GPU; correction receipts включены в build-receipt.json.


## I13 — peer staging и scaled HC-down: реальные bounded components

Оба запуска завершены standalone natural exit0 + lease0; actual I13 восстановлен, health/auth/loaded idle подтверждены. CPU-only builds шли отдельно от GPU measurements. Production policy не менялась.

Peer-stage originalL24 IQ3_XXS/Q5_0: unchangedbf34 kernel, computeGPU1, sourceGPU0, один bank47621632B requested. Шесть changed-input parity cases exact; ABBA includes all32rotation copies+metadata+compute. W1m1 local0.053730→stage0.823230ms, tax0.769500; W2m10d20distinct local0.195367→stage15.448869ms, tax15.253501. Broad integration NO-GO: old cold-route holdout не обобщился. Это не controlled comparison с предыдущим direct-peer graph benchmark, transport драйвера не установлен, engine/fullfit не проверялся. Archivec672fbbb1dfce14052755d3a6bb157e608190288f1169ede635fb13fa46f404e;61files rootverified.

ScaledF16 HC-down: six originalBF16 matrices39,321,600B, T32/141/405. W4096/X512 roundtrip guarded, F32acc/output, conversions+D2Hguard+sync included.90checks,60takes/30fallback,45numerical,6under/overflowguard cases,216timing samples. Пять матриц принимались; L0 с tiny weight fallback и положительным tax не скрыт.

- T32: mean6fixtures wall1.018819→0.552308ms (-45.789%).
- T141: mean6fixtures wall2.196844→0.863499ms (-60.694%).
- T405: mean6fixtures wall2.430505→1.184793ms (-51.253%).

Maxabs0.000118255615, NRMSE1.10715578e-06: exact conversions не равны exact GEMM. Public32MiB workspace/atomics-not-allowed отличаются от canonical shim/default handle. Реальная activation admission, model quality и E2E speed пока UNKNOWN. Archive9fe4982bb4a7ad72198c6ca5d1fc7ba48f750e4190b89af1d2a502b7a04101fd;50files rootverified.

Next: existing Gemm scratch_elems permits bounded call-scoped conversion (<18MiB with shadow output atT512) without newGPUallocation, IF owner/stream/span and serial lifetime checks hold. Full-array guard may reject because one real activation is tiny. First publish only original BF16 output; collect admissions/errors on actual short+remount, then decide whether normal numerical candidate deserves AgentOps/ABBA. Do not transplant micro % to HTTP or sum gains. Artifacts A/{hc-down-f16-short,peer-local-stage}-i13-component-v1, raw archives, root verifiers and reviews S/hc-down-f16-short-i13-review-v1 preserved.


## I13 — actual HC-down admission и уточнение fullcache memory gap

Original UD/BF16HC194/rawFP32SliderT2, split10/23/36, logical393216, KV32768, slots15887, прежние1600/2300 reserves. One-file reference-output observer ELF09c280af; CPU build23.341s, unchangedbf34 expert library/191849N4object. GPU run mtp-serve-run-20261205-053844:20/20 исходных inputs, native protocol/tokens/MTP exact относительно фактического I13;7/7 lookup/cache oracles. Max tested10240, append4096/512/405/141/32 + remount32. Это проверка observer, не numerical-model quality и не новый256K gate.

1920 short HC-down calls,1667 takes/253 conversion rejects (206weight-only,43input-only,4both);86.8229167%. Все реальные W/X finite/nooverflow.115,241,920 comparedF32words,105,805,689different;maxabs0.001220703125,maxNRMSE2.886812239e-6. T32 228/256 admit,maxNRMSE8.1118e-7;T141112/128;T405103/128;T512104/128. Canonical BLAS handle unchanged, no explicit newGPUallocation; real library retention is not claimed zero. Scaled roundtrip operands are exact, reduction arithmetic numerical. OriginalBF16 result published throughout; do not claim quality/speed of F16 candidate from this.

Outer job/lease=1/1 honestly preserved: post-validator wrongly expected observer onT4096, which existing default exact HC BF16 clone consumes before this hook. All20 requests and naturalQUIT0 had already completed. Root replay verified every actual nativeT/PP/DONE, reference outputs, seven semantic oracles, all1920short calls, and640original clone-down calls. Corrected only external analysis filter forsource-proven4096/4093; no hardware rerun, no raw/frozen edits. Archive140020B/73files SHA0e2d85aaed488702a0f7d7d4f55b400597076a6617ed5e9f05b12c48d47e32e4. Restore actual31dc/health/auth/loadedidle verified PID686214. Root verifier and corrected analysis atA/hc-down-f16-short-i13-live-shadow-v1*.

Next numerical candidate STRATA_HC_DOWN_F16_SHORT remains defaultOFF/source-only: same lossless W4096/X512 checks and existing scratch, boundedT1..512, no persistent F16weight image. Admit→F16F32acc publishesY; reject→canonicalBF16. Need ordinary ABBA then actual tests-pass and relevant context/state checks before main/prod. No new throughput claim yet.

Fullcache source review independently replayed30pins/18v10overlays and actual26request trace. No new exact≥128MiB saving found. Atclosed-old-caches owner1 literal deficit is2024MiB (not old2086), but this is oldpolicy shortfall, not unpaidallocation. Session/adapter/KV alreadypaid; borrowed expert tail stays inside full hipMalloc and cannot be counted as allocator-free HBM. READY does not mean fully warmedTG: firstW2 actual owner1/2 netHIPfree drops4,325,376B each,owner3double. API bias/split-sampler exact requested2,486,272B onowner3, plus lazy snapshot streams and MTPpromptgraphs. Source inference about4MiB kernarg does not establishHBM attribution.

Installed read-only profiler receipt: rocprofv3/core7.14 SDK1.3.2 git2b22ab0195cc1461cd9abf3b969e9dd7c10af350. Allocation+scratch/limitedHIP census can separate publicHSA allocation events and first-use graph/module/stream changes; privateROCr/KFD residual remains a stated blind spot. A short firstTG/repeat census is next, not another256Krun merely to rediscoverknown4.125MiB. Existing physicalfullcache labsuccess remains outside normalproductionadmission. No arbitrary new128/256MiBfloor.


## I13 — normal HC-down F16: ABBA positive short TTFT, AgentOps ещё не доказан

Candidate defaultOFF STRATA_HC_DOWN_F16_SHORT, один source delta gemm.cu. Original UD/BF16HC194/rawFP32SliderT2, LOOP/MTP/context/split/slots/reserves сохранены; N4 SHORT/DIRECT и Q5 включены в обоих arms. CPU build22.828s, ELF d433903d0f1a0f6b5a46fccfabd510221803b5e8e06a2e09a19b752741340c22; native expert library bf34 и N4object191849 unchanged. Source manifest a21fe09bae9ec5beb50b21c49d6080759f356948160a28b2815ba50976f9038b; patch ceb85a022e618b2843c593a1419b3818c2f35416b95b66375c50b76d8e0e71aa.

Run mtp-serve-run-20261205-055741: C0/N1/N1/C0,40requests,16/16 semantic checks, naturalQUIT0 всех4arms. Root independently replayed actual native T/PP/DONE, input IDs, actual ELF, guards and restored production. Контроли совпали с actual I13; два кандидата совпали между собой. Cross-policy equality отсутствует: C04519tokens вместо493. Numerical output admission нельзя называть exact оптимизацией, хотя входы и веса roundtrip-convert без потерь.

Два наблюдения на policy, means TTFT:

- cold instruction171:2684.534365→2524.252839ms,−5.970552%; identical17-token correct answer, MTP8/8.
- cached append32:1052.200487→996.054069ms,−5.336095%; identical16-token correct answer, MTP7/8.
- remount32:1233.767911→1173.535301ms,−4.882005%; identical16-token correct answer, MTP7/8.

Candidate ranges ниже control ranges во всех трёх проверках. Это bounded ABBA observation, не confidence interval. Cold6K lookup16920.894→16908.891ms,−0.071%, practically unchanged; large prefill здесь не ускорен. C04 TTFT−5.443%, но wall13236.656→13808.058ms,+4.3168%, MTP229/263→237/281, output493→519. C04 не считается успешной coding task; более быстрое начало не даёт права заявить faster tests-pass.

Каждый N1:896short HC-down calls,794takes,102conversion rejects (98weight,4input; inadmissible/capture0). Takes88.6161% в этой workload; не переносить86.823% прежнего observer как неизменную маску. Штатная цена pointer/range checks, conversions, guard D2H/sync и BF16 fallback включена в wall. Новые explicit GPU allocations0; private library allocation budget отсюда не следует.

Archive124195B/101files SHA416d2ea2cdd50d625768ce0b90046b45342ccf142826726c640f7a96324b8698. A/hc-down-f16-short-i13-model-abba-v1-root-analysis.json и verify_hc_down_f16_i13_model_abba.py; job/lease0/0, actual31dc/healthy/auth/loadedidle восстановлен. Следующий gate: unchanged canonical HTTP и три checkout→patch→tests-pass tasks, numerical classification, fresh histories, zero argument errors; сравнить все trajectory/acceptance и E2E. Никакого promotion по одному micro/TTFT screen.

Fullcache census source independently applied to canonical I13:18files,4protected CMake/N4/Q5 sources unchanged. Старый attach_loop_borrowed не готовил N4 ShortState; добавлен симметричный zero-explicit-allocation prepare до публикации. Это новая hardware qualification boundary. Five requests6144/1→241/1→10240/128→241/1→10240/128, original IDs/sampler. BOOTTIME/PID/ordinal markers не добавляют GPU fences; PP transition включает drain/park/refill/map/ledger. Runtime/source frozen, GPU census ещё не проведён. S/fullcache-first-tg-census-i13-runtime-v1; source manifest b1a6a824ab6f8f504964ed88a1c0341a6851afbb1be9a0824ea08cc957c33abf. No reserve cuts, no new admission floor.


## I13 — numerical HC-down: правильные AgentOps, отрицательное E2E; переключение гипотезы

Run mtp-serve-run-20261205-063120, C0/N1 на одном ELF d433903d, только HC_DOWN_F16_SHORT0/1. OriginalUD/BF16HC194/rawFP32SliderT2, N4DIRECT/Q5, Python/API, KV32768/context393216/split10/23/36/reserves/profile/limits/seed сохранены. Complete metadata/fixture gate выполнен на MI50 доlease. Fresh checkout→inspection→patch→tests,3/3 each, zero tool_argument_errors. C0 совпал с actual I13 trajectory/final source/usage и всеми24nativeDONE; N1 — numerical, exactness не требовалась и не получена.

- parser-hold:109.779537→121.810653s.
- tokenizer-spans:137.254938→144.142589s.
- runconfig-atomic:89.799845→98.134217s.
- Sum tests-pass336.834319963→364.087459056s,+8.090963%; один ordered pair, все3tasksмедленнее.

Это quality PASS на трёх regression tasks, но speed FAIL по основной цели. API completion tokens9034→9926; native generated8999→9891. Native requests24→25, у runconfig появился дополнительный ход/tool call. Native MTP4029/4945→4476/5388: acceptance улучшилась, но это не компенсировало большее число токенов и дополнительный agent cycle. Across-task API PP136063.2→143168.0ms, TG194485.6→214560.7ms; эти суммы относятся к разным numerical trajectories, не являются same-work kernel speed comparison. Short-TTFT ABBA−4.88…−5.97% остаётся верным ограниченным наблюдением, но не qualified AgentOps acceleration.

N1 actual short coverage1408calls/1225takes/183guard rejects; weight154/input36,7overlap, inadmissible/capture0. No fixed take-mask. Natural nativeQUIT0 обоихarms, job/lease0/0, actualI13/health/auth восстановлены. Root replay проверил874exportedfiles, реальные initial-bad/final tests receipts и final source hashes, nativeDONE/coverage/flags/lineage. Archive3828542B SHA d3070a323b9f91d4b1288d53799ecf5f7b2e656d981b2b79ac85e5226e3777a1. Root analysis a4841bb37a81e673e3fdca6361a3f8f793648a2d608ac72a94de77f142a4f00c; A/verify_hc_down_f16_i13_agentops.py. F16 source остаётся лабораторным defaultOFF, не main/prod. Дорогие reverse/long gates для этого проигравшего кандидата не запускаются.

Source-only immutable-W certificate audit: current W guard fused with conversion, отдельного scan нет. Exact early fallback для certified-bad W мог бы убрать conversion/readback/sync у10.94%calls; для good W без дополнительной weight image всё равно нужны BF16 read/F16 write и X guard. WeightRef/load-scoped certificate должен исключать Q8 temporary views/reload; никакого global pointer cache. Это возможная exact оптимизация относительно F16 candidate, но не причина продолжать проигравшее E2E направление сейчас.

## I13 — first-TG allocation census: сохранённый abort и исправленная обвязка

Actual census runtime b957f92c0e7602ff68dc29fa7ebc9d0446b2832f0022dd0fb95d7f5c1789efc0, CPUbuild103.220s; bf34expert library/191849N4object unchanged. V1 run mtp-serve-run-20261205-062153 не дошёл доREADY,0requests. SDK buffer callback вызвал fatal Permission denied:'/app/.rocprofv3'; SIGABRT handler вошёл в finalize→flush ожидание собственного callback thread, main ждал code-object rwlock. Два сохранённых GDB snapshots подтверждают стек. Это ошибка temp-path observer harness, не performance/memory-residency результат и не доказательство engine deadlock. Root остановил только exact lab container после проверкиELF; recovery не отключался. job/lease1/1, I13 restored healthy/auth. Original frozen inputs/raw/errors неизменны. Archive103803B/87files SHA6259807282ebb75e2712e80829e98b8e39dd502ff75536471fffdcb2e4705066.

В installed SDKtool найден ROCPROF_TMPDIR. CPU-only test той же image/UID1000/nativecwd/app записал10000realroctxmarkers и finalized CSV/JSON за0.634s, stdoutempty, GPUdevices не передавались. Это проверка buffered I/O, не GPU qualification. V2 создаёт owned/census/tmp и передаёт ROCPROF_TMPDIR; nativeELF/argv/UID/cwd/requestplan/guards не изменены. Frozen54files input80820B SHAe49f9baff807231c2f120b1c46a357f4ea7c7dec237be4a145d67b9f2adbeeb4, manifest866eb99b8da665d1db6a98bc4dffcd97396c79d25c303473b6c15aaa641e7ef2. Five requests, actual W2 witness required in both cold10K,30BOOTTIME phases and finalized correct-PID/nonempty-HIP JSON required. No private-allocation completeness, no normaladmission claim.

## Следующий дешёвый architectural discriminator — normal partial split12/24/36

История проверена: old B3/c0ba cuts12/24/34 и16/24/32 не дают квалификации нынешнего UD+Slider. Existing partial UD13/25/37 armM одновременно менял KV20480/cache6656. Для12/24/36 actual current normal screen не найден. Новая гипотеза сохраняет normalKV32768/cache3300/reserves1600/2300 и originalprofile; logicalvisits12/20/20/12 вместо10/20/22/12, шесть segments0→1→2→1→2→3.

Selected raw requested-byte ledger (canonical/native/session/FP32adapter, не full allocator ledger): owner0+251706928B,owner1+10257200B,owner2−261964128B,owner3unchanged. ПереносятсяL10/L11 наowner0 и repeatedQSA L23 наowner1; owner2−512expert identities. Нельзя из этих чисел вывести actualslots/hit-rate/fit. Source guard сейчас жёстко10/23/36; нужен explicit opt-in prototype с preserved default path, qualified credits/unusedRoPE/8+8mixer ranges. QSA-last boundaryL23 отдельно проверяется через completedvisit3 event/copy drain, owner-streamcommit, all-local-layer journal/save/rewind; hardware state/STOP gate остаётся обязательным. Прототип готовится отдельно от F16/fullcache, GPU/build ещё не выполнялись.


## I13 — completed first-W2 census: scratch attribution bounds

Run mtp-serve-run-20261205-064829, fullcache lab ELF b957f92c, originalUD/HC194/SliderT2. Five fixed requests6144/1→241/1→10240/128→241/1→10240/128,2oracles, repeat outputs/protocol/MTP exact, naturalQUIT0, nativeN4 factors26/42/38/22. All24576 original experts resident at six boundaries, native W2 no misses/evictions. This remains lab admission, not normal fullcache production qualification.

Original job/lease1/1 retained: JSON398098723B exceeded frozen256MiB export guard only after completed requests and profilerfinalize. Scoped collector accepted only the two exact size/SHA files; original raw/frozen input never edited. RawJSON has194 invalidUTF8 bytes in110 HIP argument kname values. A derived reversible escaped projection plus exact byte-offset journal reconstructs raw SHA60d33e5acbe244e477ad87afc3b8084055d759820c6b2b2a8e4e030b3ee33a2c byte-for-byte. No lossy decode/ignored errors/key or numerical edits. All814188 unique HIP CSV/JSON event keys match;928 allocation and14scratch records verified with actual PID, BOOTTIME phases, agents/PCI/queue handles.

At first W2, owner1 queue4,owner2 queue8,owner3 queues15+13 each FREE1966080→ALLOC5898240B: requested net3932160B (3.75MiB) per queue. RepeatW2 has no growth. Correlation/ancestor0 and no dispatch domain mean kernel identity is not proven. Native pre→complete HIPfree falls4325376B onowners1/2 and8650752B onowner3. Whole-request physicalfdinfo deltas5906432/5906432/11812864B are separately sampled; there is no physicalpre-native sample. Do not subtract them into an alleged driver overhead. First cap1 epoch owner3 unexplained+4194304B remains.

Native phases contain no ordinary publicmalloc/free/instantiate/update/module/streamcreate events; first/repeatW2 each131hipGraphLaunch. Nine of928 allocations occur in PP, remaining919 outside native phases. No drop0/private-allocation completeness/normal admission/speed claim. The known2024MiB normal admission deficit is far larger than these measured scratch increments.

Analysis S/fullcache-first-tg-census-i13-analysis-v1 manifest bf63d1a93fe186bd50247e7c8c504504e6643f734fffed36fad13e2667a574e7; root independent verify_census_i13_v2_root.py and result e2f3aa6e03891934930c4a70fcb1f8d4814b138720bc39ea88d716b5a4071a26. Rawarchive26726775B/98files SHAe7ee0048e71cb684b3c491abd3b71b06ca452187766bf952c6aecdd3a65919c5, allfiles onNC/MI50. Actual I13 health/auth restored.

Loaded-symbol resources are not executed attribution: gr_oneW2 private12B/VGPR84, block_scores_multi private48B/VGPR68/staticLDS16512. The48B allocation arithmetic fits 60CU×32waves×64lanes×48B, but this alone proves no kernel cause. qsa_select.cu QsaScoreRows dynamic pointer-array indexing is a future source-only exact hypothesis; adjacent ScoreSlotKeys already uses unrolled pointer selects to avoid local copy. First compile-resource discriminator and actual row-score parity, not blind scratch attribution.

## I13 — actual normal split12/24/36: narrow wins, task qualification pending

SourceV1 exposed an overlooked lower mixer host guard permitting only7/9; run070658 C0 completed10requests, candidate failed eager capture beforeREADY with invalidargument. V2 adds count8 acceptance to existing generic16-entry math and no arithmetic change. The next outer screen failed only because a copied component executable lost mode0755. V3 uses original executable CMake output with X_OK preflight. Original failures/exits/archives retained; no retroactive pass.

V2 source manifest e13a5e6b3bb5cfcf460048914f52defc099e8f19002bbaf6dafeaa2a44e22ea5; patch550668744255c9413e3d5045928b7ff47f85b862a86c119f9f3188cbd06247bd. CPUbuild29.055s; same C0/N1ELF690178887bfc21c5ba65f73167931748d12f8cc9ecc553d09b33234cbe45d7c2, bf34expertlib/191849N4object unchanged. Linked component uses the actual runtime engine library, original16 layer mixer fixture; probe4cc2e73b. Owner1/2 8+8 groups:96strict+192inplace+192changed-graph+512timed checks bitexact/finite/canary/immutable/cleanup,64timing samples. W1/W2 serial24 versus grouped10nodes perowner. This component proof is not model state/STOP qualification.

V3 run mtp-serve-run-20261205-073208 job0/lease0,20requests,8/8 semantic oracles, each arm naturalQUIT0, actual I13 restored. C0 exact actual I13; N1 changes only opt-in split12/24/36. KV32768/context393216/cache3300/originalprofile/reserves1600/2300 unchanged. Actual slots4271/4004/3992/3620→4385/3877/4094/3620; total15887→15976. This changes CPU/GPU expert arithmetic, so cross-policy is numerical. N4 owner factors20/40/44/24→24/40/40/24; allcaptures and expected topology verified.

One ordered pair, not a qualified gain:

- Cold instruction171 identical17tokens: TTFT2682.979→2586.598ms (-3.59%),wall3044.105→2933.783ms.
- Append32 identical16tokens: TTFT1045.945→1026.015ms (-1.91%),wall1440.613→1398.660ms.
- Remount32 identical16tokens: TTFT1226.339→1205.282ms (-1.72%),wall1621.583→1576.951ms.
- Cold6K lookup TTFT16904.245→16872.609ms; no material large-prefill win.
- C04 numerical trajectory493→614tokens, TG10486.4→13065.3ms, wall13269.228→15772.223ms (+18.86%); MTP229/263→279/334. C04 is not a qualified correct coding task. Both approximate47tok/s illustrates why throughput cannot decide AgentOps quality/time.

Root verify_normal_split_i13_v3.py independently replayed all99archivefiles, actual native topology/captures/slots/N4/DONE/protocol/component/physical boundaries and restore. A root tuple-versus-JSON-list representation mismatch was normalized in analysis; no raw change. Analysis faeb4178579dd30d9a69885f62c518cb58be80b7b7965285d860d5d51b986c10; archive107449B SHA d146b54f156987f7dce91c377ec5c39238a877beb1eb102acf65bbae3947b45b. READY/LAST_DONE snapshots do not measure peak or CPU misses. Next unchanged3 checkout→patch→tests-pass tasks, then state/STOP/256K only if promising; no main/prod topology change yet.

## I13 — reprioritization: HC execution order and COW bound

HC DCOL is a component-only exact-intended experiment in the whole existing gr_oneW2 kernel: only down-CTA mapping changes from token-major to adjacent-token row-major,82same CTAs, same reductions/instructions/data/counters. The hypothesis is second-token weight reuse in L2; counterargument is delayedtoken0 down completion. Keep launch402×256/dynamicLDS10240B, compare actual compiler VGPR/private/LDS before timing, sixoriginalBF16HC matrices37.5MiB and graph/stream changed-input parity. Prior paired-down+22–23% regression concerned the isolated paired-down implementation, not wholeHC (full_candidate_enabled=false). DCOL is not another arithmetic pairing. Prepared source patch29a55eb32b2b5cb7598a20341eba71da20a74c5ef2b4f6c51cd933d72a88f6b8; component-only build inputbebed0a8766427ad7d8d4b6485f832418968f280c17dff538073a0c53bc8d5a0, frozenmanifestd7942a17d5cfb2f9864218b55c64088be262552a601b3a5bb3c8be9a3ceae94d. No GPU result or production dispatch change yet.

COW retained-prefix old patch still applies cleanly to I13, but changed charge accounting can alter FIFO/remount under pressure. OldI6screen42requests exact and one6K save178.15→105.49ms is not AgentOps qualification. Current actualI13 control has16snapshot saves inclusive2808.17ms in336.834319963s; even perfect removal of entire save stage gives only0.8336947% for these tasks. This is an optimistic bound, not measured COW gain or long-context bound. Defer expensive integration until a workload justifies it.


## I13 — whole-HC W2 DCOL: exact, measured, insufficient end-to-end leverage

V1 CPU compile/link succeeded, strict only-fused_gr archive gate rejected46 changed HIP objects. Target-wide probe define plus global resource diagnostic altered build inputs. Original build.exit1/log/source/member readback preserved inA/hc-gr-one-dcol-w2-i13-runtime-v1-build-failure; no GPU ran that binary. V2 scopes both define and diagnostic to fused_gr.cu only. Every other archive member now byte-identical canonical I13, strict gate retained. Fresh source/build,49.246s, componentELF edfd62edde77d488963580e8a374e3625fb68fcb4840458e8c0ae33d4a51c21a, mode0755. FrozenV2 artifactb6a1d13e18a7ddde086bed1d8636fcf67a2833a5a39dd0751bb2d42b593aaff1; patch90fc308f71087e4957225e4e921b3a4223285a2884c2a70842cce94b14c58f02. Reproduce via pinned patch/freeze_build_hc_dcol_i13_v2.py; inherited prepare_source.py is old-generation lineage and would regenerate the obsolete target-wide definition.

One transient SSH launch failure was resolved after150s and actual recovery inspection: sameboot, no V2 input/source/build/PID, GPUlock free, solehealthy actualI13. Only then retried launch; no duplicate experiment/recovery bypass.

Actual compiler resources for same wholeW2 kernel: stock VGPR84/private12B/spill2/SGPR36; DCOL VGPR81/private0/spill0/SGPR32; both occupancy3, staticLDS48, launch402×256/dynamicLDS10240B. Source changes only downCTA job/signal index mapping, no arithmetic text change. Reduced register/private use is an observed secondary effect of compilation; experiment is not solely an isolated L2 effect. No physical queue-scratch reduction follows from this.

GPU2 component run mtp-serve-run-20261205-075759,1.318s inner wall, natural exit0, job0/lease0, actualI13 health/auth restored PID771212. Six originalBF16 HC fixtures,37.5MiB down weight rotation, synthetic finite activations.144whole-output cases (threepatterns/fourpending-write masks/inplace+separate),24changed-input graph checks and6finalsame-data replays bitexact; canaries/source immutability/sync zero/reset/checked cleanup PASS.217rawrecords,24timing samples, each192wholeHC calls, graph/stream ABBA/BAAB/ABBA. Explicit source SHA before/after, no model/weights/runtime serving changes.

- Graph event median52.6533276→52.4058342us/call (−0.470043%); per-round−0.491/−0.416/−0.405%.
- Stream52.9262498→52.75000135us (−0.333008%); per-round−0.300/−0.532/−0.306%.
- All six candidate samples below all six controls in each mode. One GPU and synthetic inputs, not model confidence interval.

Decision: park integration. Historical fullcache diagnostic has W2HC union1744.59286ms/10268.6ms (16.9896%); multiplying its share by this different-workload micro delta suggests only0.057–0.080% totalTG reduction. This is an illustrative Amdahl projection, not a measured E2E gain or rigorous causal bound. No expensive state/AgentOps/model qualification for a tiny component signal. Evidence also says eliminating spills alone is not a large speed solution here; no measured L2-hit attribution was collected.

Root verify_hc_gr_one_dcol_i13_v1.py replayed all83archivefiles, kernel-member identity, compiled resources, raw cases/samples and actual restore. Rootanalysis30de281a91580a35b78d7c03ed23f771a6d823c54a6bd717c3e3ed4e2a605d96. Archive267802B SHA08e63466ea64039ed6e8bdf045fe774b927cff6953cfae26754f613ac924308d. Raw and complete reproducible sources remain NC/MI50.

## I13 — next hypotheses must address observed task cost

Normal split realAgentOps C0/N1 started only after completedHC restore/collection, no CPU build/compression during measurements. Frozen72files inpute77cb01e2950c39208b855bd89c2f3310c8784bd4690aceae22ddacb26af657c, manifestdcb00d033b1c5f05889f779364e491b290d16915ae19921304cc92cbe8907f1a. Three original tasks/limits/API/reference unchanged; controls require actualI13 trajectory/DONE equality, candidate numerical quality. Outcome remains pending in this entry; one pair alone cannot authorize promotion.

QSA source packet S/qsa-row-pointer-select-i13-review-v1, patch ef761518e3c1f5cab6b5ad1df0ff15c121c3180f4e7887543d79497ea2ef0ade, has one +10line pointer-selection hunk and host structural/address proof. NormalI13 uses shared keys(srow.n=0), but generic compiledkernel contains own-row dynamic pointer arrays. Own-row compatibility improvement cannot be presented as present shared-path speed. Existing short-context profile has block_scores_multi union39.906984ms/10268.6ms, inclusive complete-elimination ceiling0.388631%; long-context impact unknown. Only a cheap matched compile/resource discriminator is warranted now, not another large model matrix.

Placement comparisons are numerical even with unchanged stored expert bytes. Native IQ CPU uses ggml Q8_K activation and CPU reduction/exp, while GPU native IQ routes use Q8_1 and their own reduction/exp. More GPU residency therefore can alter token trajectories and MTP; correctness/time must be independently qualified. A future arithmetic-preserving offload would need real quantizer/GU/SwiGLU/down parity rather than an assumption that identical weight bytes imply identical forward. This is source analysis, no new compatible-kernel prototype or gain.

Fullcache normal admission remains2024MiB short onowner1 at the actualv10 accounting point. Current COW/QSA/scratch changes cannot plausibly close that gap. Official-donor GU-only composition is being assessed against preserved original down/nonexpert/HC194/Slider; minimal bytes, placement, native CPU/PP support and numerical quality are separate gates. Do not substitute old RESMP quant-of-quant provenance for a qualified checkpoint or loosen reserve/fullcache guards.


## I13 — normal split12/24/36: real tasks pass, total task time regresses

Completed mtp-serve-run-20261205-080116, job0/lease0; actual canonical I13 restored healthy/auth smoke, soleKFD PID780843. Both arms use candidateELF690178887bfc21c5ba65f73167931748d12f8cc9ecc553d09b33234cbe45d7c2, canonical Python and original UD+HC194+rawSlider. Delta only10/23/36→12/24/36 plus required topology opt-in. Three original checkout→patch→tests tasks, same golden tests/limits/sampling. Root independently replayed889archivedfiles, initial failing tests, successful actual tests, final source hashes, nativeDONE, mixer/capture/N4 counters, same-harness identity and control exactI13 lineage.

- Parser110.031858819→107.248033082s, seven turns each; same final source, different trajectory.
- Tokenizer137.364878259→134.734790995s, six turns each; different final correct source/trajectory.
- Runconfig89.935619726→128.660092136s, eight→eleven turns; different correct source/trajectory.
- Qualified sum337.332356804→370.642916213s, +9.874700347%. Both3/3, zero tool argument errors.
- Native requests24→26; generated8999→9721; read prompt28974→32924; MTP4029/4945→4382/5312. These are changed tasks trajectories, not an equal-token throughput comparison.

Decision: park split, no reverse/state/long matrix and no production change. One pair is insufficient to estimate broad task-success distributions, but it rejects this candidate as a deterministic task-time win. Initial small TTFT/TG benefits and extra89 cache slots do not override the measured correct-task regression. This is the second recent example (after numerical HC F16) where a locally faster component changes the output trajectory and loses the real task. Original failures V1 mixer8 admission and V2 execute mode remain preserved.

Root analysis96b575db09ffd9d04a0bba058dc2050c7028dc0c8282512342c3734bb98e2e57, archive3884834B SHAe5b7066217d59d39d6c5b7836bc88c6b67ce85388e7f37afcde77d405148e61b. Reproduce verify_normal_split_i13_agentops_v1.py; raw receipts and sources inA/R/normal-t2-split-12-24-36-i13-agentops-v1[-raw].

## P7 — official GU-only palette: bounded header result, next actual kernel discriminator

Independent subagent packet S/layer-selective-original-ud-i13-review-v1 was read and offline recompute rerun by root. Official Unsloth revisionf5d175de2cf7f720d45d6064019a81fcf056e986; six mixed tensor layouts,720new expert descriptors,567316B public metadata/headers, no tensor payload in that audit. Source/header manifestf5f5f72e28fb79c5a3fbdb31a6ebac902f63ec69b4b9dd405ee5869a5b36f144, analysis3ea1c6187313828b7bfb77dc4eaffa472f4e24150a2eb7660bc16ba52fb1af7b. Publisher/LFS/revision and claimedDynamic3.1 are pinned; full high-precision input→LFS conversion/imatrix chain is not proven.

Owner1 split13/25/37 needs2024MiB less payload at actualv10 closed-cache epoch. Seven compatible GU layer changes (13–19, L18 fromIQ1_M rather than incompatible IQ1_S gate22/up16) save2050MiB, four repeated-core layers touched,3,342,336,000B future GU payload. Eleven IQ2_S GU changes13–23 also save2050MiB, eight core layers,5,911,347,200B payload. Both leave only26MiB size margin at that epoch; neither is a measured fit or quality result. Seven changes are more severe per layer; layer count cannot rank quality. Original down/nonexperts remain unchanged.

Other owners also require savings506.5/987.5/997MiB. Seven/eleven examples solve only owner1 arithmetic. Across the inspected palette the minimum-count frontier is3/7/5/5 layers, not seven for the complete model. Original-core preservation onowner1 fails even if only noncore down were also reduced; primary plan retains all down. Single-owner paper results must not be presented as whole-model full residency.

Existing native_experts v4 supports separate per-role file/offsets, allowing compact selected-GU GGUF alongside original native shards, without copying52GiB or changing the runtime format. Gate/up must share a type per layer. Original fullcache guards intentionally reject a new payload/layout; any mixed variant needs fresh explicit pins and normal-admission qualification, not deleted checks.

Actual runtime gaps: CPU role-view16 missing (22alreadycovered); current gfx906 direct MMQ GU18only. IQ2_XXS16 usesQ8_0 shared layout, IQ2_S22 Q3_K; require explicit template dispatch and exact config checks, not a loose whitelist. New component source is being prepared with default-OFF STRATA_MMQ_DIRECT_UD_IQ2 and unchanged arithmetic; production prefill eligibility remains closed until real-byte parity/performance gate. Root fetches only16selected experts per layer13/14 forGU16/22, preserving original UD down6/20, exact206/range bounds and duplicate-response hashes; this is a component fixture, not a new model or claim of full-LFS verification. Next: changed-input graphs, all supported J/partial groups/canaries and source immutability, then decide whether a mixed-model quality discriminator is justified.


## P7 — actual IQ2 CPU/GPU primitives, and rejected lossless storage discriminator

Production remains canonical I13. No new model checkpoint or serving path has been promoted. Completed GPU lease mtp-serve-run-20261205-084740, job0/lease0, actual31dc2701 restored as PID805708; health/auth smoke verified. CPU-only builders received no GPU devices and preserved production.

### Actual donor component fixtures

Pinned official Unsloth revisionf5d175de2cf7f720d45d6064019a81fcf056e986. GU16 from UD-IQ1_S L13/14; GU22 from UD-IQ2_XS L13/14, experts0–7 and504–511. Sixteen bounded exact206 public ranges, each independently fetched twice,60,620,800B payload/121,241,600B network; all responses equal. Original UD Q5_0 downL13 and IQ4_NL downL14 read locally twice with independently reparsed headers. Original weights unchanged. Four composed component blobs126,156,800B total; remote fixture manifest58adbcca5dfd99bdedc74c156bc727b18acd9c5fcbe6baa909e1dabfa77e8bec. Full donor LFS hash not verified; these are component samples, not a qualified model.

### CPU role-view16

Default-off strict enable literal1, original arithmetic unchanged. Only native_expert.cpp.o changed in actual CPU library; componentELFdef8037749ba7cc8d6fb956c01e67056b7962792406fffc23b9f669fd71af41c. Four fixtures×four actual experts×threads1/4 gives32positive processes and96 width cases1/2/32, full-output memcmp and finite checks pass. Two16/flag0 refusals preserved. Read-only role mappings, view copied_bytes0; all86fixture files unchanged before/after.

Thread1 median view/blob ratios16:6 widths1/2/32=.77433/.80335/.89503;16:20=.77168/.80724/.90760. Thread4 noisy, including16:6 width2 median2.14654 slower. This proves actual-byte role-view arithmetic and eliminated blob copies; it does not qualify a uniform CPU or model speedup. GPU full residency would avoid these misses, partial-control quality still needs measurement.

Initial SSH-banner failure occurred before remote launch; after157s read-only recovery proved same boot/production, free lock and no job, then a single retry ran. Natural CPU component exit0 in13.135s; production PID780843 remained. Root rechecked122exported files and all96cases. Analysisf79feb07a160ff8cbae4e49536daa04475c7d710532ebd556c945dc0c9771910; archive62303B SHA1095fa5bddbe3920468f7bdc6df0bc4c938d9cd33229a7bb632c35e143084bf6.

### Direct resident IQ2 GU MMQ

Default-off STRATA_MMQ_DIRECT_UD_IQ2 extends only16/22, with exact gfx906/wave64/config guards;16 usesQ8_0 SRAM,22 usesQ3_K. IQ2_XS17 remains excluded. Original tile arithmetic, first-minimum selector and down128-row shadow remain unchanged. Component leaves serving mmq_plan eligibility closed. Actual build45.061s, only moe_mmq.cu.o differs in libstrata_mmq.a, no compiler diagnostic flags, componentELF90ce54f65cae8229ba06dae303b0d537c77915a603d7c317a26f6c3f7e4151f5.

First leaseV1 stopped before measurement because root outer harness omitted required STRATA_Q5_0_MMQ=1 for original down6. Empty raw/explicit guard failure and job1/lease1 preserved; actualI13 restored. V2 changes only that owned environment flag, same ELF/fixtures/validators. No guard was relaxed. V1 archive176916B SHAdb30ec23dc44c5871b68edbe9b1b63b0b6b7c11e85eb4e409e2eccece39fd542.

V2 actual GPU2:4fixtures×18cases×two phases×direct/graph =288 full-byte GU/SwiGLU/Q8/down comparisons,72 changed-data graph checks,72 full-source immutable audits. Bounds/ids/activations change at fixed addresses; ragged/sparse/empty experts and supported J8/16/24/32/40/48/64 covered. Canaries/finite/empty no-op/checked cleanup pass. Wrapper completed17.569s. Graph correctness is separate from streamed performance timing; no captured-parameter update claim.

Three ABBA timing repetitions after two warmups, complete quantize+gather-or-miss/shadow+GU+SwiGLU+Q8+down group, excludes upload/readback. R8/all-hit paired median GPU change16:6−17.6645%,16:20−17.6906%,22:6−17.0315%,22:20−16.7235%. R80/all-hit−3.99…−5.58%; mixed8/16 smaller gains. All-miss mostly near parity, but22:20/R1+5.456% median; do not claim universal speedup. These percentages are neither prefill TTFT nor decode nor AgentOps speed. Root independently replayed88archive files, validators, source/member/build pins and restore. Root analyzer initially mishandled a Docker pass-through env word without '=', fixed local receipt parsing without GPU rerun.

Analysisdee9a681198234092683ac373e321864694209a6c5792230386877ef9f59b8a6; archive188789B SHA3d57177e895a5e21e468f5897b57834ff3822c44745f8778490bc4ebf92503e3. Reproduce verify_iq2_gu_direct_i13_component_v2.py.

### Lossless original expert storage — cheap size rejection

68 real original UD expert-role samples, first/middle/last tensors per type and experts0/31/255/511,52,531,200B read. Existing libzstd1.5.7, one CPU31/nice10, no GPU devices/downloads/weight changes. Whole-role zstd3, independent64KiB frames, and reversible block-byte-column transform+zstd3; every roundtrip exact. Original GGUF headers reparsed and source stats unchanged. Component0.940s.

Best byte-column mean compressed/original by type: Q5_0 .997455, IQ3_XXS .981202, IQ4_NL .984496, IQ2_S .987663, IQ4_XS .983026, Q2_0 .894234. Type-mean extrapolated owner1 saving209,804,117B≈200.09MiB vs2024MiB admission gap. Even using the best sampled per-type ratio gives~311.34MiB, before codec/index/scratch overhead. This is a sample extrapolation, not a universal entropy bound or measured whole-model compression. The gap rejects developing these three GPU codecs now; park this branch. Analysis4f382bae66baea0268e54e1eab575ecdb1cbf1bf2ee5e2378481834ecae151ae.

Next bounded integration: retain all original down, nonexpert tensors, HC194/rawSlider/MTP/N-gram, create only selected published GU tensors in a mini-GGUF using native v4 per-role refs. Root must validate actual I13 native family, including reused B3 engram shard4, and container resolution of symlinks. All-owner size margins are not a physical fit result; no reserve cut and no ALL_RESIDENT shortcut. Numerical quality/real AgentOps and same-checkpoint partial/full comparison remain mandatory.


## P7 — GU21 materialized; actual serving build and first model gate

The actual MI50 materializer completed naturally in1229.743s, job0, original production PID unchanged.42 selected complete gate/up roles from pinned official Unsloth revisionf5d175de2cf7f720d45d6064019a81fcf056e986, exact206 ranges, independent double reads19,424,870,400B network.9,712,435,200B selected payload packed into9,712,438,432B mini-GGUF; no quantizer and no original weight writes. MiniSHA0dec996f5ec6096d92b6e5aefe5745c7ee3c5bfedfd28ea6e435e97da404c67f; new native-v4 map856325a941e0e2725689d1e7d0c85f9c4638c9430bc56ada72c972cbadeae23c; quant manifestd5f425d7271a3dd1fe9618451dc64e9b26ec305376915dce17fac242df568ba6. Full donor LFS hash/upstream BF16-to-quant recipe remain unverified; published-byte provenance is not a quality checkpoint claim.

Destination /home/radneon/models/qwen38-flash-next-ud-selective-gu21-i13-v1 uses selected-gu.gguf only for21 selected GU pairs, all512 experts per role; original down24,274,534,400B and all remaining original roles/nonexperts referenced unchanged. No experts.bin, original native family includes reused B3 N-gram shard4. Same-path readonly mounts cover model and release-tree symlink targets; keep --native spelling through the new native-view. New mini/map/metadata made readonly after fullSHA/readback; original asset identities checked. Container/model qualification is next, not inferred from host composition. Unsupported format/shape/tail guards and down42 remain closed in the new direct path.

Root independently reran composer host contracts23positive/26negative and the bounded fullcache accounting. GU21 changes3/7/5/6 layers across owners, only four repeated core layers16–19; this is a size-selected experiment, not sensitivity-ranked optimal quantization. Payload owners13,697,024,000/12,845,056,000/12,845,056,000/11,770,265,600B sum51,157,401,600B. Original down and nonexpert tensor quality are preserved byte-for-byte; gate/up numerical quality is not yet qualified.

Actual serving CPU-only build36.437s, PID819083 natural exit0, no GPU device access. Candidate ELF01561368196cd7dfb017bf2b920f2c36a5d7a322809f2ba100be77c4638eba68 combines qualified native CPU role16/direct MMQ16+22 and target-specific prefill eligibility. Only native_expert.cpp.o/moe_mmq.cu.o/prefill.cpp.o change in their libraries. Existing libstrata_kernels.a and N4 object exact I13; CPU/GPU probe ELFs bit-identical to actual component qualification. MMQ library47d4088363b2f84baaa47b49de00d8daf39264c59dc88f7c7b2e88511af01a75. No compiler diagnostics, checkpoint merge or fullcache extension in this ELF.

Frozen iq2-selective-i13-screen-v1 input57files380442B SHAc9f099c81e1784266ab34a56d8b9dd4234737d09b93e625a8f3cf00dc01c50ed; manifest968ff838e11c4e7fcfd4c17cc5b4e694e407734b8fc3ce02ed25c1f6ee7e68ef. Same ELF, ordinary split10/23/36/KV32768/owned4096/cache3300/reserves1600+2300/logical393216, original HC194/rawSliderT2/CD0/MTPW2. C0/C1 original and Q0/Q1 GU21, within each pair only directIQ2 flag0/1; CPU role16 flag1 identical all. Ten unchanged requests/four JSON oracles per arm; exact output/protocol/MTP within checkpoint and C0 actual I13 lineage required. This is not AgentOps, STOP/long-state or ABBA qualification. Before GPU, two harness port bugs were fixed (arm-token boundary and N4 topology label),39positive/8negative extracted checks passed; no guard relaxed.

### Fullcache admission boundary

GU21 late owner margins93.5/26/50/103MiB are counterfactual from old v10 closed-cache epoch. They are not current normal allocator PASS. Ordinary owned4096 bootstrap reserves extra2880MiB primary/3143MiB secondary, then old lab v10 closes partial caches and open_sized allocates full payload without reserve check. A new explicit GU21 profile must validate the entire48-layer layout and maximum whole-tail contract, preserve original profile, and check actual payload+R<=free before each final allocation plus actual free>=R after touch. R=[1600,2396,2396,2396]MiB unchanged; no force fallback or reserve reduction. This is a new profile-specific literal-reserve admission, not a claim of byte-identical old allocator behavior.

Maximum borrowed-tail first[5465,4424,4621,4635],hidden[1191,1720,1523,997],bytes[2480460800,3360972800,2690227200,2523366400],total11,055,027,200B/5431suffixes. Old4819/11,053,900,800 constants must remain confined to old profile. arena0 means STRATA_LOOP_PREFILL_ARENA=0; native dense arena stays1. Same max_blob2867200 and PP main2479436800, so payload shrink does not automatically shrink scratch. Root recompute exact accountingddbcf91f4e7ab2d9cc0881c49b769f6a150917576b120634b244b3229c26e342. Actual MMQ module/first-use allocations still need measurement after positive partial-GU21 quality.

Next gate: completed four-arm model screen and raw replay → original/GU21 real checkout-patch-tests-pass tasks → only if quality passes, explicit fullcache reserve/startup/five native requests without profiler. No new promotion while these remain pending.


## P7 — GU21 screen passed; real AgentOps rejected the checkpoint

Completed iq2-selective-i13-screen-v1 on the actual serving ELF01561368:40 requests/16 JSON oracles, all raw protocol/state-visible fields replayed. C0 actual I13 lineage preserved; C0/C1 and Q0/Q1 outputs, cache and MTP exact within each unchanged checkpoint. This qualifies the narrow direct-IQ2 serving screen, not hidden state, long context or AgentOps. Q0 already uses gathered native MMQ; it is not FP16 GEMM fallback.

At the same ordinary split10/23/36, KV32768, cache3300 request, owned4096 and reserves1600/2300, physical slots grow from[4271,4004,3992,3620] to[4524,4598,4226,4017], +1478. In this single-order screen originalC0→GU21Q1 append32 TTFT1055.360→947.558ms, remount1236.549→1130.505ms, I012685.022→2335.739ms, 6Klookup16910.385→16766.041ms. Direct flag alone on original model did not produce a useful gain: append1055.360→1057.609ms; C04 same493tokens/TG10465.1→10461.0ms. On GU21 Q0→Q1 append961.086→947.558ms; C04 PP2548.4→2501.8ms. TG drift with a prefill-only flag is not causal evidence. Across checkpoints C04 changed493→748tokens, wall13248.184→17993.269ms and remained wrong. Never report that answer as faster coding.

Screen archive487115B/129files SHA f06e6233b8eadfbc4b143c1ea1e7a74eab92f5d0e7bf49c0de3482ec550b313f; independent root analysis e0ca02923d3ad6186c90816f04036012d66a129a01b04a9f3365a74a27a49a98.

### Real checkout → patch → tests-pass, unchanged three tasks

iq2-selective-i13-agentops-v1, run093530, same serving ELF01561368 and canonical production Python/harness/limits/sampling. Both arms use actual raw UD/HC194/Slider T2/MTP; only checkpoint/map and direct-IQ2 opt-in differ. C0 exact historical I13 control lineage passed. Actual I13 production restored at completion; quality job1/lease1 is intentional negative classification, not a restore failure.

- OriginalC0: parser109.961072s, tokenizer137.385469s, runconfig89.812731s;3/3, zero tool-argument errors; qualified sum337.159272s.
- GU21Q1: parser117.542080s, tokenizerFAILED (model_length_without_tests_pass), runconfig132.583977s;2/3, zero tool-argument errors. Qualified sum is null.
- Parser7turns both, final source exact but trajectory/usage differ. Runconfig8→11turns and final source differs, both tests pass.
- Failed tokenizer:5 read-tool calls, zero edits,6turns,4096 generated tokens in last response. It correctly describes sorting spans, max-end and half-open comparison, then repeatedly rechecks those ideas and reaches length cap before writing/running the patch. A quoted special-token literal also splits the HTTP reasoning/content fields; it does not erase the measured native4096-token generation or create a tests-pass.
- Native counters:24→27requests,8999→11531generated,28974→33981prompt-read; MTP4029/4945→5184/6320. These are different trajectories; do not compare them as equal-token throughput or add short-TTFT percentages.
- No reverse-order/long/state gate or promotion of GU21. No token/turn limit or oracle changed to rescue the candidate.

Archive4212940B/894files SHA774f197bb739af09fd8b1dd10c8694d8ae5102f1764193033dcadcf46818eb53. Root replay validates actual tests/code receipts, all raw request/response/native protocol, configuration/source provenance, artifact hashes and actual restoration. Analysis SHAa83a1b6431ec7103116ef059d09286918a9dab5698a1ada73e86fc2568bb3fbe. This is evidence against the size-selected GU21 partial candidate on this suite, not proof that every lower-bit checkpoint fails.

### Reserved fullcache source — reviewed, still unbuilt

gu21-fullcache-i13-source-v1 combines exact I13 v10 fullcache (observer removed, borrowed N4 setup retained) and qualified IQ2 serving. New named STRATA_UD_GU21_FULLCACHE profile preserves old original-UD guards/constants. Capture requested6656 before ordinary clamp; validate all48 NativeFmt/144 role-file-offset bindings, full24576slots/51,157,401,600B, all predicted whole-tail geometry before retiring caches, actual free−payload≥[1600,2396,2396,2396]MiB before allocate and after touch+sync. No reserve reduction, shrinking fallback or second PP allocation charge. Pin11,055,027,200B/5431suffixes. Old phase/mask/canary/drain/refill/publication ownership preserved.

Root host13positive/895negative on actual composed map; independent plain and ASan/UBSan replay same counts, patch applies to exact I13. Source pins92f748438337e5c9837b5049958fbc07d923251493850ecbb0db82878bbe21e3; patch7ee7cb157da1b873f77b7933c17fccfdfe45f5282e97fef58a54fea762699741; review manifest752e031813600e21d01a00178fe3a825253b4b08e8f469e25498fe9c8c7ce31b. This is only a late actual-free contract, not an ordinary allocator equivalence or future-allocation proof. Historical26MiB owner1 margin is not a new hardware measurement. GU21 quality failure blocks treating it as the next qualified fullcache baseline.

### Next bounded direction

Q6 K2560 lookahead component packet prepared from exact I13, no serving selector or weight changes. Existing executed-profile large GDN-QKV/Z/QSA-Q Signed W2/R2 union1469.06ms of instrumented10268.6ms, about14.31%; a10% isolated gain would only have a loose1.43% inclusive TG ceiling. Source-only one-step next-weight loads preserve runtime K/stride, same FP expressions/order/XOR and original210B payload. Actual compiler/ISA must show useful scheduling without new spills/LDS or lower occupancy before any GPU run. Existing12 original payloads reused, no downloads. Package prepared-manifestc86de11f5618f667486f3f0132410f01c25f01b73d033606816ce23802767c57; frozen compile artifact478336f57a92f80fb8089476057add1957430287afdc153e802b276a71d8862c.

The next quant decision must be informed by sensitivity/calibration and unchanged holdouts; do not keep swapping size-selected roles until these three tasks happen to pass.


## P7 — corrected causal interpretation: quoted think end changes budget control

The old GU21 result remains2/3, tests-pass sum null. Raw service.log and native-DONE prove a controller confound: Q1 tokenizer turn06 contains `text = "<think>a</think><|im_start|>b<|im_end|>"` inside fenced Python. Old parser switches to content at the literal close; actual server counts reasoning only while parser.state==reasoning. At native cap3072 it logs thought2437/action=continue, then runs1024 more tokens with prompt16695=13623+3072, one token read and no wrap IDs. C0's corresponding long thought reaches3072/action=wrap and adds18 wrap IDs. The old failure therefore cannot isolate quantization sensitivity. Actual4096 generation, zero edits and failure are still real; replay is not a retroactive tests-pass.

Candidate changes only OutputParser._quoted_think_end: inspect tracked code context through the pending prefix before deciding a non-adjacent quoted close. Server9a591aa2, limits, prompts/tasks and sampling unchanged. Candidate frontend427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d; patch524abb218f7e74b2243d5c14aaabca4bcbe69f0cee0edf20dc7da37c667c93e5. Root independently reapplied exact one-method patch and reran114host tests:75existing parser,18budget/wire,17prior targeted and4new. Initial isolated replay omitted the sibling recon directory and failed import; original input pins were valid. Corrected replay copies the unchanged sibling; all114 pass. Host receipt098251a6589e7941d1034cb8f1df89bbd95b967103dcd80ad3e7035ddfdf47d6.

Actual old text replay at widths1/7/16/64/full restores the GU21 response to reasoning but recovers zero calls. Scripted ByteTokenizer with the actual Service proves original3072+1024 unwrapped continuation vs candidate wrap at3072; this changes a future prompt, not merely JSON field labels. No actual model recovery claimed. The preserved newline escape still makes literal closing-tag+newline inside unclosed code ambiguous; no full Markdown/token-identity guarantee. Source packet S/quoted-think-end-i13-budget-fix-v1 is archival and needs its pinned original NC inputs/sibling recon for host replay.

The next actual C0/P1/Q1 discriminator uses the same01561368 serving ELF and ordinary split10/23/36, KV32768, cache3300, reserves1600/2300, logical393216. C0 is originalUD/old frontend; P1 originalUD/fixed frontend; Q1 GU21/fixed frontend+already qualified directIQ2. C0 strict historical I13 lineage retained. P1 quality can qualify separately even if Q1 fails. All3 original tasks, budgets, test oracles, sampling, native QUIT and failed-lease restoration remain enforced. Independent harness21positive/18negative host review passed; actual metadata admission is repeated before lease. No quality gate is loosened and no shorter wrong answer earns a qualified total.

## Q6 K2560 lookahead — actual compile discriminator rejected

CPU-only canonical HIP7.14.60850/clang23 build completed87.72s; original payload, W2/R2 runtime geometry and serving dispatch unchanged. Only existing native_mmvq.cu.o changed. Component ELF04a2f61c3d2cde4f27c1268b410fe50362e9e7771b7004172125509ed3c00f61; objectbfc7e228d53ca5ea0bf89147ed8d18c74d88c2c1733a272521ede4bbdc8161df. Actual extracted original baseline SignedW2R2 kernel bytes exactly match I13,1836B/SHA630943be165a2ce10170634906cfc420750ffdc6bea1b73b9b27921100604831; candidate2460B/SHA3c4a19703637dab1ef57c9fbc02098316471fa458aeeb53bfcf4e69bb89c1505.

Metadata VGPR46→58, descriptor allocation48→60; SGPR22→24, private/spills/LDS remain0. Register-only wave64/SIMD ceiling5→4. This is a static register limit, not measured active occupancy. Declared compile-first gate rejects that loss, so no GPU arithmetic/timing run and no serving promotion. Static opcode counts are not dynamic HBM traffic measurements. Initial objdump extraction failed on a read-only mount; extraction was retried on SHA-verified writable copies, original build unchanged.

Decision SHA db769e9f4fbeb8e893fe84f7de32f4c50fd919cbac425695bf32ed305f50c938; archive4593748B/30files SHA28594b4321c2b77451a628b25c0bfbf308683257187419b5c8c6cadbb319d2f1. Full ISA, metadata, compile commands and build receipts saved. Do not spend more GPU cycles on this lookahead variant or infer bandwidth/occupancy benefit from source-level overlap alone.


## I14 — quoted think-end parser correction, actual AgentOps qualification

Actual three-arm run: /home/radneon/strata-rd/qwen38-looped-20261201/mtp-serve-run-20261205-101636. Root analysis SHA 786c4b90c0583e7c29e90bf275daaed2cdf1224f5fe1a9a0daabd24200288124. Full archive SHA e835e8f0404418c9eeed335b826f67e00597142a0d3fc67e4fe2e577990dfbad. All raw tests, task patches, source/config/native-DONE/capture/N4/QUIT and restored actual I13 verified.

C0/P1 change only the frontend method. Original UD3/3 in both, zero tool-argument errors, sum 337.124672→336.367958s (-0.224%), one ordered pair. Strict original C0 historical I13 task/source/usage/cache/MTP lineage passes. Cross-parser trajectory/state-visible equality: {"GPU_hidden_state_claim": false, "all_observed_exact": true, "application_history_source_usage_exact": true, "cross_policy_exactness_required": false, "native_DONE_cache_MTP_exact": true, "numerical": true, "tasks": [{"final_source_exact": true, "task_id": "parser-hold", "trajectory_exact": true, "usage_exact": true}, {"final_source_exact": true, "task_id": "tokenizer-spans", "trajectory_exact": true, "usage_exact": true}, {"final_source_exact": true, "task_id": "runconfig-atomic", "trajectory_exact": true, "usage_exact": true}], "timing_compared": false}. No broad speed, hidden-state or new256K HTTP claim. Native context qualification is inherited only while canonical native ELF and model/runtime policy remain unchanged.

GU21 fixed frontend result: {"checkpoint_quality_pass": true, "qualified_total_tests_pass_s": 387.3399616509996, "tests_failed": 0, "tests_passed": 3, "total_tool_argument_errors": 0, "zero_tool_argument_errors": true}. P1/Q1 comparison: {"change_percent": 15.153644272455868, "observed_exactness": {"GPU_hidden_state_claim": false, "all_observed_exact": false, "application_history_source_usage_exact": false, "cross_policy_exactness_required": false, "native_DONE_cache_MTP_exact": false, "numerical": true, "tasks": [{"final_source_exact": true, "task_id": "parser-hold", "trajectory_exact": false, "usage_exact": false}, {"final_source_exact": false, "task_id": "tokenizer-spans", "trajectory_exact": false, "usage_exact": false}, {"final_source_exact": false, "task_id": "runconfig-atomic", "trajectory_exact": false, "usage_exact": false}], "timing_compared": false}, "quality_eligible": true, "tests_pass_s": [336.3679578690062, 387.3399616509996]}. The old GU21 failed run remains failed. A new successful result would validate the corrected controller on this suite only; it does not retroactively qualify old runs or prove broad lower-precision quality.

Merged change is only OutputParser._quoted_think_end plus four portable regression tests; source frontend42790268/server9a591aa2 unchanged server. The114 pinned host suite passed before hardware; integrated repository79 parser tests pass. Tests expose188 subcase failures on old parser and none on fixed parser. Preserved newline recovery is still text-ambiguous in unclosed code. Budgets3072thinking/4096output,12turns, original three task fixtures/sampling and native arithmetic are untouched. Build the committed tree, verify canonical31dc ELF parity, then prepare/select an immutable I14 release with I13 rollback. No GU21 assets are selected by this parser-only production change.


## I14 production baseline — parser fix deployed, native bytes unchanged

Canonical main40340dd4da9815914f7b950a8ceffda8a963daeb, treec9ed79b1daf922dd8775100bfb0c74896dbc8560; actual CPU-only build20.743960s. ELF31dc2701fa5ddd161df79952b15be96944c7803c69f20026b72c0dcbcad422c9, kernelsbf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1 and N4 object191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c are bit-identical I13. Eight existing native host tests and four portable parser regressions pass in the actual image;79 integrated Python parser tests pass. New frontend427902685155e23ea65c2a4f9be08ad37892b1697ae6e7a476a3add02b40322d, server9a591aa2 unchanged.

Immutable release `/home/radneon/strata/releases/gfx906-ud-loopfast-i14-40340dd4-20261203`; qualification66ca8ba5b74f4f3d1a1f0488838ede87406d851b522ea5903ada70b6565dcd79, configf3fc66b322b50d8df55f67164001a01e244d603b032306d6cd4d14198c5877fe, selected Composed2e94038349e600fa4103b3a610aae857ed52fa06bcd8ea34428631e127daf82. Cutover/production exits0; actual soleKFD PID870215, bootcff06aea-3ff4-4c4f-bb04-b6177944335e at independent readback. Read-only host/container binary/server/frontend mounts, actual process release arguments, loaded/idle authenticated health, unauth401, model alias, token counting and natural-DONE reasoning wrap checked. Production slots4271/4004/3992/3620, split10/23/36, reserves1600/2300, all earlier qualified native paths retained. Original assets symlinked, no weight/download/requantization changes. Same ELF cannot by itself identify I14; check Python/config/mounts as well.

Actual receipt `/home/radneon/strata-rd/ud-loopfast-20261203/deploy-i14-40340dd4-20261205T074725Z`; NC `i14-release-preparation/actual-production/` contains fresh independent identity, status, authenticated HTTP and dispatch proof. I13 Compose backup and release retained for rollback. New lease SHA253911f5c59157cb7c1fec64834f253a3c31aa5c3f36cd64390a64ade25db65a adds actual frontend/config/read-only mount checks before and after the existing recovery mechanism. Native256K qualification inherited because native bytes/config/assets unchanged; no newly measured I14 frontend256K/state-bitparity/393K-full or throughput claim.

The completed three-arm actual model run has1320 archived files, archive6257856B SHAe835e8f0404418c9eeed335b826f67e00597142a0d3fc67e4fe2e577990dfbad, root analysis786c4b90c0583e7c29e90bf275daaed2cdf1224f5fe1a9a0daabd24200288124. C0 original+old parser337.124672s, P1 original+fixed336.367958s: both3/3, zero bad tool arguments, same final patches and observed application/usage/cache/MTP trajectory. Difference-0.224% is one-order noise. Q1 GU21+fixed387.339962s,3/3; +15.154% vsP1, more turns/tokens, different trajectories. The earlier old-parser GU21 failure stays2/3 and is not rewritten; fixed actual tokenizer task now passes with the unchanged3072 cap correctly wrapping. This restores causal interpretation, not proof of overall GU21 quality or speed.

Next: original IQ3 GU generic entry includes pass3/4 although actual verifier W1/W2 can supply at most2 entries/expert. Prepare isolated chunk2 entry; require actual original symbol/ISA parity and a register/LDS discriminator before GPU. GU21 fullcache remains source-only, actual fit and partial-v-full AgentOps unmeasured; PARKED with further low-bit compositions and KV precision reduction. Existing assets/results are retained. The latest live-goal scope edits and the measured +15.15% tests-pass regression support continuing original UD/INT8 KV specialization. No new GU21 build or fullcache GPU gate. Exact memory/lifetime and safe admission remain useful only when they help original-checkpoint E2E.


## IQ3 W1/W2 — actual compile, measured component, no model claim yet

Two isolated canonical HIP builds completed on MI50 without GPU devices. V1 chunk2: metadataVGPR70/allocated72, SGPR68, code6612B; V2 additionally fixes the already-guarded N2560/F640/row980/up627200 geometry: VGPR69/allocated72, SGPR56, code6308B. Original metadataVGPR79/allocated80/SGPR78/code14680B. All private/spill counts0; staticLDS1024. Register-only wave64/SIMD ceiling remains3. Original production symbol/resources are unchanged except a proven PC-relative pointer relocation to the identical1024B IQ3 grid SHA46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d. Do not call raw code bytes identical. Only iq_kernels.cu.o differs; no serving dispatcher changed.

Initial compile-only decision parked both variants because the expected wave threshold was not crossed. Fresh NInfer09d8227db516e56cea0be3d770ed98cd2a6ebf9d donor review and the materially smaller instruction footprint/LDS justified a bounded component measurement despite unchanged wave ceiling. Production already selects pass1/2/3/4 by actual entries; the candidate removes unreachable pass3/4 and fixes geometry for this specific W1/W2 scope. This is not a generic copy of a CUDA unrolling optimization.

Actual fixed V2 probeELFd849806ec875bdce27fbc5bc226b453adcb4c4058d17da88b7317a5cab9c7ceb, original L12/L24 32-expert corpora, physical owner1 gfx906, synthetic activations, all four devices visible. Both fixtures pass72 parity rows/144 graph checks/36 canonical production anchors each, complete GU/scratch/H/Q8/output/guards and input/weight immutability. Captured pointers retain addresses while values/expert pointers/tok/dst change; every graph replay has a fresh reference. Dynamic GU LDS actually captured11520→5760B. No measured occupancy claim.

One ABBA per representative shape/mode: graph GU event time−3.0747..4.4502%; complete GU/SwiGLU/Q8/down−1.8498..2.7061%. Direct launch GU−3.1034..4.4312%, whole−1.5315..2.6756%; all eight cases per scope improve in this sample. W2 distinct-expert graph whole: L12 167.9925→164.5401µs; L24 188.8375→185.3025µs. Shared-pair graph whole:126.5675→123.1425 and135.5975→132.1375µs. These are component timings on synthetic inputs, not all-model speed or AgentOps success. Continue only with a narrowly guarded serving path and matched model measurement; do not multiply old profile shares into a claimed production gain.

Run `mtp-serve-run-20261205-112453`, experiment `iq3-gu-w12-fixed-i14-component-v2`, lease/job0/0. I14 restored soleKFD893270, actual native+frontend/config/read-only mounts/authenticated idle health verified. Root replay analysis2f7b0ea6356706f4b1b8110b688b6bf94c795b50df1f26e252ee56aa7c0012a6; archive168234B/73files SHAc2c1dd4815e837485d41627039e7c0c11a5f1bb22ad0ea3611dd997110f53e24.

V1 harness attempt was a real pre-lease failure: legacy consumer expected P/build-ud-loopfast-i14.exit while the actual successful build wrote R/main-i14-build.exit. No lab/production stop occurred; before/after identity keptPID870215. Original lease1/job5 receipts retained. Root verified actual build receiptc5fc6cec04adafb68f902830680a9ffa4bebc6724d179a85adab00bdb50d7c23, source89b21bdc078c1b74c46c1b5179f80c50e8c9cc88d5a21643f91b72399e1eee9f and ELF, then published a compatibility symlink to the actual exit file. No fabricated success receipt, legacy gate deletion or recovery change. V2 also distinguishes pre-lab failure from failure to restore. NC source/readback and the failed attempt are preserved.


## Existing-ELF MTP width screen — actual W3 execution is slower here

Run `mtp-serve-run-20261205-113248`, harness `mtp-width-i14-screen-v1`. Same canonical I14 ELF31dc2701, original UD/HC194/FP32 Slider/INT8 KV, split10/23/36, ownedPP4096/credits4, reserves1600/2300, configured393216. Each fresh process gets original warm6Kcap1 then codingC04(241 input IDs, cap1536), unchanged greedy options. One order O2/S2/S3; no ABBA or AgentOps quality claim. Native inputs/DONE/IDs/QUIT, actual ELF/PID, capture shapes and9 READY/DONE sysfs samples retained. No transient peak or actual resident-map hash is exposed.

O2 optimizedW2:493 tokens, TG10454.6ms, post-first47.060624tok/s;229/263 drafts87.0722%;263 actualW2windows, average38.252091ms; prompt2326.4ms/TTFT2328.311878ms/wall12781.701956ms. Slots4271/4004/3992/3620. Eighteen captures include three child verifiers. S2 serialW2:479 tokens, TG12653.8ms,37.775214tok/s;225/253 drafts88.9328%;253W2windows46.760909ms;prompt2327.2ms/TTFT2329.108799ms/wall14981.799725ms. Same slot counts, no identity hash. Twelve serial captures. The seven disabled policies are targetcredits2→1,message,carry,join,mixer-stack,foreign-PLE-late,unused-RoPE; other27 active policies source-reviewed and retained, including spec-independent SKIP_UNUSED_GEMM_WS.

S3 serialW3:584 tokens, TG16345.9ms,35.666436tok/s;347/472 drafts73.51695%;236 actualW3windows65.005339ms, zero actualW2windows, proven by native offered-wide conservation rather than capture alone. Prompt2767.1ms/TTFT2769.089295ms/wall19113.825068ms. Slots4271/4004/3992/3619 (one fewer on owner3);18 captures with widths1/2/3 over six serial visits. S2→S3 changes only spec/mtp-max-t among invocation policies, but it changes kernel dispatch/storage, one slot, arithmetic and generated trajectory. Therefore this is not an isolated width-only effect. Generated IDs/protocol/MTP differ in every pair. C04 is historically not a correct-task oracle; none of these numbers establishes AgentOps task success or time-to-tests-pass.

Observed TG: S2−19.7307%vsO2;S3−5.5824%vsS2 and−24.2117%vsO2. Wider targetwindow costs+39.0164%vsserialW2 and+69.9393%vsoptimizedW2. The generic wider mode is not a viable current speed candidate, so do not promote it or merely remove W2 protocol guards. A future wider path would first need cheap evidence of lower target cost and a correct wider credits/carry protocol; high acceptance by itself is insufficient.

Lease/job0/0; actual I14 restored soleKFD900644 and frontend/config/read-only mounts/authenticated idle health verified. Root replay76e1ede31068ad6303d5ae4802823435f153212deaa316bdcb6c14a0a9a0b220; archive166396B/113files SHA186dbad29f883c081e4a014011f61df28da7bfbe89c5e6805e1934b43b102c3a. Root preparation initially caught only nondeterministic rg reference order, retained the failed preparation and compared normalized complete source references/pins; no GPU run was repeated for that. JSON tuple/list representation was likewise normalized only after confirming exact values. All six actual requests and natural QUIT pass, not synthetic host results.

Donor refresh pinned NInfer09d8227db516e56cea0be3d770ed98cd2a6ebf9d, PR626 sorted router selection. Source/doc receipts in `donor-final-decode-refresh-i14-v1`: narrow GU, side-stream preparation and sorted local top-k are mechanisms, not transferable NVIDIA throughput. Our route_v2 already uses wave64/DPP and preserves a different selected-weight reduction; porting sorted top-k must retain those bits and justify its remaining cost. Current dflash2.cpp changed since e6260205, while the separate native-conversion DFlash2 guide remains unchanged and documents a BF16-KV/no-pipeline path; the generic loop guide covers more features. Do not collapse those distinct documented configurations into a claim of turnkey4-owner gfx906 DFlash2 support.


## IQ3 guarded serving integration — actual component PASS, model pending

The six-file source candidate preserves generic native_expert_grouped ABI and adds native_expert_grouped_loop_verify with actual verifier n/K, only at LOOP callsites. Strict process flag STRATA_GFX906_IQ3_GU_W12 unset/0 OFF,1 ON; unsupported values fail. Fixed GU18/N2560/F640/layout/mode7/phase0, W1/W2/K10/capacity and actual gfx906 guards; down6 additionally requires existing Q5 LDS selector. Prefill/general/width3 remain on generic dispatch. No expert, precision, context, placement, allocation or coordination policy change. Kernel body reuses the already measured fixedNT2 arithmetic exactly. Host check13 positive/41 negative plus72 valid/8 malformed routes, sanitizer and actual archived-record validator replay passed; those are host checks, not GPU results.

V1 CPU-only actual compilation completed both targets but build validation exited1 because dequant_bf16.cu.o additionally differed. Root narrowed this to a HIP compilation UID change b7fe77e81cc922e6→8f5434e55ec3e0b: all102host/87GPU functions byte-identical, GPU text/rodata/resource notes and host text/relocations identical, normalized complete symbol records equal. String/symbol/hash tables reflect that UID and reordered string pool. Exact old/new object digests are pinned, not a generic ignored-object whitelist. First checker rejected string-table ordering; corrected only set/order normalization, retained failed attempt. V1 exit1 is preserved. Fresh V2 build19.361s exited0, identical V1 compiled targets, with the narrow actual proof a37967fe54ab02fbf478da2c89d51c5f7eb26a0bdfe79567c62ca87298577739. Other library changes are only verify.cpp.o and iq_kernels.cu.o.

V2 serving ELF0735ed9fb6f9e3e48905b0f26252b6b389350dda440cc09699cdb47c8d7e1246; probe843cc02319bb3cbcb141ff184ad2f501b2012315364f7bdcac8d5e6897508bf6. Actual new kernel metadataVGPR69/allocated72/SGPR56/code6308B, no spills/private; static wave ceiling3 unchanged. Original IQ3 kernel instruction stream unchanged except independently resolved pointer relocation to the same1024B grid. Build/ISA archive5901191B/27files SHA2b79fc6fe9fb8da33041412264ad2d899793ea14fb5cc83972d010ba34f32b59; source receipt aaa8da1e967353a560de76713f15edf375e227b0001b519ca5f5d033d52526c1.

Actual component uses the same serving wrapper and source original L12/L24 weights, synthetic changing activations/metadata, physical owner1. Fresh OFF and ON processes:144 parity rows,288 changed graph checks,96 captures; complete intermediate/output bytes, guards, original input immutability and prior canonical component fingerprints PASS. Captured symbol/LDS prove ON actually selects NT2 while OFF remains legacy. One ABBA per shape/mode: OFF direct−0.223..+0.065%, graph−0.166..+0.297% (noise); ON direct−1.616..2.484%, whole graph−1.807..2.690%, all tested cases faster. These are component-only observations, not model/AgentOps speed or committed-state qualification.

Experiment iq3-gu-w12-serving-i14-component-v1, run mtp-serve-run-20261205-120050, job/lease0/0. I14 actual native/Python/config/read-only mounts/authenticated idle/401 restore verified, soleKFD919728. Root analysis5972341755eccb69a6943f1cc89e56932977182914d9e50e2c943a0b38d1a103; archive446144B/117files SHA3ac5226aae4f56b02628baf2db24dcda9d3397cdf1b8e1c533195cc74e6e0b10. Model ABBA is the next cheap discriminator; actual model outputs/state/timing remain pending. No candidate deployment.


## IQ3 serving round closed; redirect to whole-block LoRA / coordination

First actual model ABBA iq3-gu-w12-i14-model-abba-v1, run121433, job/lease0/0: original I14 anchor then matched0735ed9f ELF C0/N1/N1/C0. All10 native requests exact against fresh I14; target493 tokens/492post-first, MTP229/263,263W2 each. Same original UD/HC194/raw FP32 Slider T2, normal split10/23/36/reserves/INT8/logical393216. Actual captures replace75 qualified IQ3 nodes per W1/W2, complete remaining kernel/count multisets equal. No resident-map hash, committed-state, new AgentOps or256K claim.

ABBA TG10442.2/10418.8/10447.1/10539.0ms, mean10490.60→10432.95ms (−0.54954%); mean verify38.378612→38.164867ms (−0.55694%). PP2328.40→2324.25ms; TTFT2330.3917→2326.2658ms; wall12819.8545→12758.0706ms (−0.48194%). OFF drift+0.9270%, ON+0.2716%. A linear trend could explain consistent residuals, but this is not an established AgentOps gain. Decision PARKED at full-model discriminator; retain exact serving source/component evidence, do not promote or extend isolated tuning.

A reverse BAAB had been launched before discovering the new working-goal priority edits. Root stopped only its owned lab container; run122936 ended intentionally incomplete after I0, candidate N1 interrupted. Frozen cleanup helper's final inspect expected uppercase "No such object"; actual Docker emits lowercase "error: no such object", so its final check failed after a successful stop. Independent readonly absence check plus completed lease actual native/frontend/config/authenticated idle restore prove recovery. Keep original job/lease1, never relabel as benchmark pass. Sole restored I14 KFD937202. Raw cancellation archive205239B/134files SHA734a22eb6701de482880cea4ab7a8f900b82a4d402bce15cef8fe5bc6d664d74. No BAAB timing conclusion. Later harness cleanup should accept the exact absence diagnostic case-insensitively after ownership validation.

First ABBA root analysis a2902038afcfe5c46b430356e48f51d0755bcbeece8459cad1d2071c5538b44c; raw303631B/170files SHAab90b7f53f78debfaec390a8ad4e43042b1baed1a48a3c5f0bf4c1be0f524b98. Failed V1 build-validation remains preserved267994B/11files SHA37e4605779a3e3655d7a37652ba6cdef9bb173551305ae08c55680c332d67407; fresh V2 experimentalbuild0735ed9f is separate, not production.

## Next discriminator: selective GDN AB / fast paths on original UD

A4 source packet S/lora-gdn-grouped-a-i14-component-v1 complete, prepared manifest6c20ae63a7e8f98093a26947b76cf1b157d53680321ee559e9b44eac60418372,5-file patch9efc3949933bc3faca337490dd9e922f03d394bfda4afa6c3a9837dba5a04f94. NC syntax/guards/lifecycle checks only; no HIP build, actual loader extraction or GPU execution. Preserve for possible grouped-LoRA composition, isolated A4 GPU round PARKED. Old instrumented I10/fullcache inclusive1.4106% A4 ceiling is not a current critical-path result.

Current root work is a fresh actual I14 partial-residency profile of native W1/W2 plus a historical AgentOps tool-turn prompt; subagent audits selective alpha/beta and globally blocked fast paths. First source finding: current alpha/beta are original BF16, so a new donor download is unnecessary for these tensors. FP32 dense merge still changes the factorized FP32 accumulation, and existing fused conv+AB uses another reduction tree; numerical and exact fusion must remain distinct. Do not remove global LoRA guards without target-specific correctness.

Actual original-UD P1 AgentOps receipts show23 task requests, PP135965.0ms/TG194190.5ms, tests-pass336.367958s. Two19-token additions cost1032.1/1028.3ms PP; five96–105 additions cost2531.6–2794.8ms. This is a workload weight for selecting the next whole-block intervention, not a speed claim. Capture current overlap/idle/LoRA/GDN/host handoff before choosing P1/P9. Keep original expert bytes, FP32 Slider, current reserves/INT8/256K and miss/commit/rollback/STOP/remount protections.


## Fresh actual I14 partial-residency profiles: C04 and first cached append97

Runtime40340dd4/ELF31dc2701/frontend42790268, unchanged originalUD/HC194/SliderFP32/T2/CD0/MTPW2/INT8, split10/23/36, slots4271/4004/3992/3620 and normal reserves. No new weights, runtime deployment, AgentOps or long-context qualification in this diagnostic cycle. Physical profiler agents report gfx906, wave64,60CU/240SIMD, product string AMD Radeon Pro VII at PCI05/08/0b/0e; do not assume64CU from the colloquial MI50 name. Analysis uses physical PCI labels rather than guessing HIP ordinal mappings.

V1 original-ud-i14-p1-p9-profile-v1, run123834, completed13 requests but job/lease1: harness used ckpt0 and intended append97 was actually cold6844. Keep failure; never treat those timings as cached append. C04 before/traced/after all493tokens/MTP229of263 exact. Clean TG10449.8/10450.7ms; traced11922.9ms, +14.092% observer overhead. First-to-last-token trace11921.634ms,888600kernel records. Bidirectional decode launch correlations: zero missing APIs/kernels and zero kernels preceding their launch API. CLOCK_MONOTONIC is confirmed by final draft drain before DONE; MONOTONIC_RAW interpretation puts the same final sync963ms after DONE and after the following GEN. No universal zero-loss claim because CSV has no drop counter.

Decode GPU kernel union11256.728ms, named compute union9447.931ms, all-GPU idle664.906ms. Wait-only without any other GPU compute1466.491ms; all control kernels without compute1808.797ms. These are interval unions, not hardware utilization and not removable wall time. Family percentages overlap. The old fullcache trace's148ms wait-only is a useful contrast, not a paired speed or quality result. Current exact original partial placement remains production.

Both wait stages classified from executed same-queue successor kernels,18016 each: GPU-plan wait -> copy_i32; CPU-expert-row wait -> copy_rows. Plan wait union1077.939ms, without other compute595.287ms (median4.32us, p95 424.48us); CPU-row wait union1801.884ms, without other compute1293.119ms (median4.48us, p95488.96us). Their exposed intervals overlap; do not add. Only33.151ms of exposed plan wait overlaps its own still-unreturned hipGraphLaunch,112.302ms overlaps any GraphLaunch. This does not justify making asynchronous HIP launch the primary architecture project. Synchronous CPU dispatch and single service thread merit a two-phase plan/jobs/retire design; source investigation only, no safe async CPU implementation yet. Partial zero-doorbell still requires an actual mailbox/epoch/PLE protocol; removing guards is unsafe.

Actual LoRA source-order attribution matched4734GDN/1578QSA blocks. All rank16A+B682.276ms (5.723% inclusive), GDN A+B526.121ms (4.413%), GDN Router/shared207.627ms included therein. GDN AB183.593ms (1.540%), conv+AB203.524ms (1.707%). Bounded attention A4+AB changed subgraph260.052ms (2.181%); whole attention span850.265ms is not all removable. A-to-B gaps only0.00043ms total: graph kernels are contiguous, so reduced launch count is not automatically an equal dispatch gain. Proceed only with whole-block component discriminator, then same-ELF native/state/AgentOps gates if it earns them. Selective audit source packet selective-gdn-ab-i14-audit-v1 SHAe2a365e2795bf4e1796b371bbb6fa7f86feaed788828281f9e90f7bec41fddcb; no GPU result from that audit.

V2 original-ud-i14-short-profile-v2, run124854, job/lease1: first append correctly read97/resume6747, but repetitions restored the saved full6844 snapshot (read0). Validator rejected this correctly; no retrospective PASS. V3 original-ud-i14-short-profile-v3, run125426, job/lease0/0: fresh process, warm6144, prime6747, equal-prefix6747, FIRST append97, W1. All5 completed outputs, reuse/read and MTP exactly match the completed clean first-five-request V2 subset. Natural QUIT/EOF succeeded, I14 ELF/frontend/config/authenticated idle restored, soleKFD958150. This reconstructs the actual historical parser-hold turn06 prompt with current Service.encode_prompt, not its original historical generated recurrent state and not a new real AgentOps task.

Clean first append97 TTFT2185.555ms/TG1567.7ms; traced TTFT2233.139ms (+2.177%)/TG1774.4ms (+13.185%). Traced append-to-first-T2233.137ms: kernel union1404.327ms, compute1403.178ms, all-engine idle360.978ms; remaining no-kernel time includes DMA. No two GPU compute kernels overlap during this short PP. BLAS GEMM578.338ms (25.898%), direct UD MMQ475.509ms (21.293%), other MMQ101.933ms; dequant19.503ms (<1%). Thus reducing dequant alone is no longer the short-TTFT answer. Consider a bounded smaller per-request chunk using the existing LOOP pipeline while retaining owned4096 buffers/placement; repeated weight work may erase parallelism, so measure first. Teacher-forced native W1/W2 and miss-blob reuse across passes remain unimplemented alternatives, not claims of acceleration.

Evidence under S/original-ud-i14-partial-profile-analysis: decode-analysis.json SHAa13a265b0a8752d62059ac13b7409f223741c4177eedffa3b50105e37eea5415; wait-stage-analysis.json SHA00c0e8d1d2235f8818c8d6af28ec86ea3678b440be232ffc70221942fb2744ba; short-analysis.json SHAc451136d6a51de7627e9d525244b83574d7056243ed232fe89c985f979fae75a. Root reproducible analyzers in A/analyze_i14_partial_decode_profile.py, analyze_i14_wait_stages.py, analyze_i14_first_short_profile.py. V1 archive34762774B/83files SHA8ae33b321d55d7de276add83166616526b255b3456de3a53202ff2f6ae6c9437; V2 archive3825165B/82files SHAed41bf8969c563f0e8d3c772a44ca88368f9114925d30468a034c36451878a14; V3 archive4413093B/83files SHAf2f3ec834d60469c95eba0701423d7f8edd62fc5a62aa6d034857bb4966bed03. V1 export initially exceeded256MiB/file: incomplete archive preserved separately, exact four trace size/hash pins allowed successful bounded export. V3 initial export hit old name allowlist before writing archive; new collector adds only V3 with unchanged size/identity/credential checks. All raw failures retained, original frozen harnesses unchanged.


## Whole adapted GDN: actual component exactness and bounded model discriminator

Canonical runtime40340dd4, originalUD/HC194/rawFP32Slider, untouched routed expert bytes. General packet S/adapted-gdn-fusion-i14-v1 prepared-manifest254992a3. Root v1 was superseded before transfer/build after noticing Release NDEBUG would remove test operations inside assert. v2 compiled runtime/probe but CPU contract failed ModelFamily namespace; actual build exit1 retained. v3 fixes only non-elidable CPU test plus strata::ModelFamily qualification; runtime/GPU source identical to prepared packet. Actual CPU-only buildexit0,20.13s with cache, existing pinned Docker/HIP flags. ELF de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a, probe7c72906d680c2afe6fd6bae21783376cdb10371dfb7264bd396b0710b10ec484. Production remains31dc.

Only engine objects verify/loop_math_gfx906/loop_device_gfx906 differ; main kernel, prefill and spec archives byteidentical. Actual ISA audit:17 old device functions/resources exact; three added functions no SGPR/VGPR spills or private memory. GroupedA4 uses24VGPR, exactAB W1/W2 allocated16/20VGPR; resource ceilings are not measured occupancy. No FP32 merge, original separately rounded base+LoRA arithmetic retained. Fixed original18 adaptedGDN layers, ownercounts0/6/9/3. One groupW1/W2 only; prefill/QSA/other branches retain original path. Seven fewer nodes per adapted attention, no extra GPU buffer, no cross-stream events. STRATA_LOOP_GDN_ATTENTION_FUSED defaultsOFF, unchanged production configuration.

Fixtures extracted through original checkpoint loader/native source from existing assets,108083096B, two representative L16/L38 + raw LoRA; no download/requantization. Manifestf1d404ee80bb26421d2d55cce8c9cde296fbd7af5dfbd919e27128f957a84a68. Actual run adapted-gdn-i14-component-v1/run132544 on physicalGPU2:12 direct,24 graph,30 keep0/1/2 commit comparisons PASS; guarded intermediates/output/history/recurrent state bitexact, canaries and immutable weights checked. Synthetic finite X/state explicitly; this is not real model/AgentOps qualification. Eight captures20→13 nodes. Whole attention alternatesL16/L38 to exceed L2; input upload/reset excluded from event timing. Both ABBA and BAAB ranges separated:

- W1 graph218.461→185.760us,−14.969%; direct229.299→192.876us,−15.885%.
- W2 graph235.031→202.639us,−13.782%; direct244.111→208.718us,−14.499%.

These are whole component latency, not tok/s or an additive forecast. Fresh full decode profile attributes only260.052ms/2.181% inclusive to the changed subgraph, so model improvement should be modest. Model ABBA prepared using original31dc anchor plus same de30 ELF OFF/ON/ON/OFF, original optimized MTPW2, unchanged placement/reserves/PP. Exact output/MTP plus capture-count normalization required before interpreting timing; state/STOP/realAgentOps later if earned. One host-only validator preparation failed because raw pairs(count,name) were converted to dict in the wrong direction; corrected before freeze/GPU, failed preparation retained. Frozen model manifestee1b998300df7df5b027109285297d867ab63409860e440e4d37e29dc04daf4a.

Actual component job/lease0/0; restore31dc/frontend4279/configf3fc authenticated idle, soleKFD982989. Archive43335B/68files SHAee862c583d87ca0e8d8e46e26ec496415e42cd77842444377ad610500a789208. Repro A/analyze_adapted_gdn_i14_component_v1.py; S/adapted-gdn-i14-analysis/component-v1.json SHA084c2eb4498c3322f99ba595b1d336b3d18822aceb228126233da2d29c024c8d. Buildreceipt25d6183ecf9debc2052980df5a694ea8bacf6663ba2f12146a1502362cfca6ac; source52b1b04314597f25f5de57a896fb7e32208ac7cb3e6e87143138746eddb44e6e.

## Short-prefill pipeline granularity: actual97 screen,405 ABBA; general policy parked

The fresh profile showed no simultaneous compute on two owners during first append97. Root host-only generate.cpp prototype adds gated per-request pp_chunk0/32/64; allocations/admission/ownedPP4096, normal reserves, INT8 and expert residency are unchanged. Scheduling changes GEMM/reduction shapes, so this is numerical, not declared exact. One added request gate only; no GPU kernel changes, all original libraries byteidentical. Candidate ELF6a65cb3781484c194c64fd654db113c4dd676f2a72ea35705fb12c914270113d; actual buildexit0.

Screen-v1/run131233: fresh engine per I0(original31dc),C0(candidate/default),P32,P64; warm6144,prime6747,equalprefix,FIRST actual97, W1. All20 outputs/cache/MTP exact, append69tokens/32of36 and same read_file. C0 TTFT2188.485ms, P32 2163.187(−1.156%),P64 2119.259(−3.163%); C0wall3745.040→P64 3682.295ms(−1.675%). One measurement/arm, not ABBA, no state/AgentOps gate. Original anchor TTFT2180.919ms. Both candidate paths restore original I14.

Append405-v2/run132934: fresh engine per C0/P64/P64/C0, same original6844 full prompt but prefix6439. No full-image snapshot reuse (actualread405), unchanged allocations and20 complete requests. Both repeated controls and candidates separately exact. Raw TTFT4000.985/4418.005/4557.255/4039.253ms: matched-ELF mean4020.119→4487.630ms, **+11.629% slower**, both ON outside OFF range. PP4015.9→4483.3ms(+11.639%). Wall5954.313→6029.908ms(+1.270%) despite a shorter generated trajectory.

Control87tokens/MTP40of46; candidate69tokens/32of36. Both ask read_file serve/frontend.py at1543; max_lines18 vs16. Strict historical max_lines16 oracle marks only candidate as equal to reference, but that is not a general semantic-quality judgment and no task tests ran. TG−20.25% primarily accompanies fewer output tokens, not a speed claim. General chunk64 short-prefill policy PARKED: repeated per-chunk weight/dispatch work can outweigh pipeline overlap. The small single append97 result does not justify production complexity or a full AgentOps matrix.

Screen archive125502B/117files SHAda9c8adaed66b35075cb004bd278e626e08df5854ec3b9ea7cb133012c3d8f37. Append405 archive127311B/117files SHA59e36f1b88976eb5c01c9722bf93588cff795affc99fccae477b44ce0589376e. Both job/lease0/0. Latest actual restored soleKFD989908, unchanged31dc/frontend/config/authenticated idle. Analyses S/short-pipeline-i14-analysis/screen-v1.json SHA9ba326bbc0e42f2c432145f5d6afee2b074cca185b5f60813217ecb1a32c9a2e and append405-v2.json SHA1b085c245fc300ed76b4fc7ea0ec59eb22d346a2055a5f2a25813e6298cdbbd2. Repro root analyzers retained; no unqualified runtime promoted.

## P9 cooperative CPU pool source prototype: bounded support for P17

S/p9-cooperative-pool-i14-v1, prepared-manifest13edd28dcaf2ddd92006989a5911c73b9eaa70768f608e91019710ab21a1571c; original arithmetic/worker/claim/epoch/task bodies unchanged. Two owned immutable job/activation/result slots, one running batch FIFO, begin/poll/output/release/drain, original GU18/down6|20 only, W1/W2 actual width explicit. Shared phase data is reset only after done AND parked workers. Host quantization remains in poll. No new thread, GPU weights or serving caller yet.

CPU fixture component must measure cost of copying/polling and losing host row-work; equal-worker16→15 gives only a theoretical6.67% CPU penalty. It does not prove wall gain. First serving integration, if earned, should target paired senior/child service; ordinary synchronous visit already publishes GPU plan before CPU work. The old void callback cannot return pending without a new output-readiness contract. STOP must retire CPU work and all CPU batches demanded by already-launched graphs; merely draining pool to ready does not scatter rows or raise verifier flags. No new GPU visits should be admitted after STOP. Bounded host help may later preserve host contribution, but a task is not intrinsically wall-time-bounded; no implementation claim.

Updated user scope in the working goal is preserved as13 unowned hunks, SHAef2e0bf68617be5bd1e4ccc08f542f66ae60e2028dac4849f841eb5d05ed6763. After the bounded GDN qualification/park, the mandatory order is P17 Miss-only partial-residency LOOP, then P16 gfx906 whole-block execution. No new isolated overlap/quant/W3 cycles. P17 needs GPU resident plan plus compact miss-only mailbox with credit/pass/cache epochs and exact current CPU arithmetic, actual all-hit/mixed/all-miss/state/STOP proof, fresh clean ABBA and real AgentOps/256K gates. P16 starts with complete adapted GDN+HC block scheduling and consumes a qualified P17 protocol if earned, otherwise the latest qualified baseline. Original UD/HC194/SliderFP32/INT8 and normal reserves/context stay fixed. Donor ATOM/FlyDSL mechanisms require gfx906-native validation; their numbers are not ours.


## Adapted GDN: actual clean model ABBA, bounded qualification continues

Actual adapted-gdn-i14-model-abba-v1/run133959 completed job/lease0/0. Original31dc I0, then same de30 ELF OFF/ON/ON/OFF; fresh processes, warm6144 and C04, fixed optimized production MTPW2, unchanged checkpoint/residency/split/context/reserves/PP. All10 requests match original anchor native tokens, cache, finish and MTP. Target493 output tokens, post-first492;229/263 MTP on every arm. Both ON captures execute18 A4+18 exactAB per W1/W2, seven fewer nodes per eligible attention; all other aggregate kernel identities/counts match after exact normalization. No per-node log/profiler in timed requests.

TG OFF/ON/ON/OFF10437.8/10326.0/10296.5/10471.9ms. Means10454.85→10311.25ms, **−1.373525% latency**,21.249695→20.957825ms/token. Verifywindow38.251274→37.710152ms,−1.41465%. Nativewall12781.865→12640.529ms,−1.10576%. PP2326.2→2328.45ms and TTFT2328.183→2330.455ms, both~+0.10%; no prefill improvement claim. OFFdrift+0.3267%, ONdrift−0.2857%; bothON are belowbothOFF. Trace visit improvement is in adapted visits3/4/5; firstthree neutral, commit~168–170ms unchanged. This is a modest measured full-model result, not the component's14–15% mapped onto the entire model.

Archive212686B/143files SHA9d3819d5298ccaaf9fe430c82cdcd169a81b6d580ed80bde90fe093305cb680a. Root replay A/analyze_adapted_gdn_i14_model_abba_v1.py, analysis SHA64aabb8f7641b2f87fab8c8a611a51ed804c576441ff59a47abbb289633bd8ff. Actual restore31dc/frontend4279/configf3fc, soleKFD998741, authenticated idle. Production not promoted at this point.

Canonical diagnostic is built separately from normal GDN, actualexit0/83.59s; stateELF95fd7c158a89bbef7e182560c78f254221b38672e23d518c0a629453c5ae3626, normalde30 unchanged. Only unchanged previously qualified generate.cpp diagnostic patch applied (a791bdae; generate4e8865a7); all normal GDN engine/prefill/spec/kernel libraries byteexact. Buildreceipt6c8801c9205381fda504261c943550ec819b336300a6b34a05f1268cb1ad34ea, sourcef79dcd0eb69062c520e0932e0abcb99752b017dc7b2bd1da3fd650daaeba8e96. Frozen state gate1890c0b4166c7f1c0259328f883e9ec10e54602c21591df0f854d61d0f1d07d5 retains16requests/arm, all15 full canonical noncancel states and prior outputs, actualW1/W2, STOP→reset/remount, directN4fixedON. Timing excluded. Real AgentOps and long gate are prepared but not executed/qualified yet; their frozen manifests676dfb5b and08d512d4 are inputs, not results.

## P9 CPU cooperative component: exact, real cost regression; standalone integration parked

Actual v1 CPU buildexit1 was only probe's missing expert_layout.hpp declaration for AVX capability check; unchanged error preserved. v2 adds the declaring header and checks required AVX2; pool implementation unchanged. Buildexit0/22.03s, probe6450c24bdae87ce44e09938b81584e2b53c2fdafcbf5096a2e6f19b1e1f15cd2. GPU/engine/prefill/spec libraries byteidenticalI14, only CPU pool.cpp.o differs. Experimental normalELFd146a68d was never model-qualified or promoted.

CPU-only component p9-cooperative-pool-i14-component-v1/run135343 uses production lease to remove contention and a container with no GPU devices. Original byte-pinned L12/L24 GU18/down20|6 expert payload, synthetic activations, same15workers/48-task partition. Actual56 fullword parity cases,156negative/bounds/stale cases,8fallbackdrains,6empty calls and2destructor drains pass; owned slot storage1166912B. Raw fixtures unchanged.

CPU ABBA L12 synchronous3.2339395→cooperative3.596057ms, **+11.1974% cost**. L24 3.257444→3.754837ms, **+15.2694% cost**. Max observed poll pair25.909us. These are two ABBA component pairs, not a modeled/realGPU overlap gain; removal of host row-work plus ownership/polling is not free. No new serving async project: retain this exact prototype as P17 support and begin P17 with canonical synchronous CPU arithmetic/pool. A later architecture may amortize the cost, but no current evidence qualifies it.

Job/lease0/0, actualrestored31dc/frontend4279/configf3fc, soleKFD1008565 authenticated idle. Archive47027B/65files SHA63fb348747ec296b3fd6786d04f96b1f62c445ccf9a913fbbcc0761f444b159a. Repro A/analyze_p9_cooperative_pool_i14_component_v1.py, S/p9-cooperative-pool-i14-analysis/component-v1.json SHA4cd38e25e915c9e982b838d26082d05c175a4fba66b21ebaf742c09a450058af. No new CPU runtime in main/production.

## P17 source/donor review: narrow depth1 protocol, fresh real demand next

Immutable review S/p17-miss-only-loop-i14-review-v1, manifest848169ae40a0e539eab51bebd813d84c180f0aaaefa561a467af4a15be0031a5,34files/1932661B. Actual40340 native source and official pinned NInfer09d8227/ATOM6e752ba primary sources retained. Root read the contract and source findings. NInfer count0 avoids host IDs/X publication and cached compute runs before await; useful mechanism, not our CPU arithmetic/MI50 performance. ATOM tags/generations live in a different device-memory/coherency setting and do not prove gfx906 host visibility.

Canonical LOOP G1 orders pre(l)→post(l)→pre(l+1). Separate one-depth mailbox per Verifier is sufficient only if all-hit never writes shared misspayload and nextmiss waits for previous result consumption. G2 preA/preB is a counterexample and remains ineligible. Keep always_publish=true: it also governs self-commit prohibition, peer fatal release and graph upload. Old ALL_RESIDENT/ar_on semantics remain unchanged. Need a new mode and explicit guards/cacheepoch, not deleting safety conditions.

Mandatory independent ready signals: missrequest/result, once/window PLE, terminal, abort. L0 all-hit must still allow PLE gather before L1; terminal must retire all-hit suffix. Both blocking run() and paired service()/done() paths require the new contract. Actual pass comes from each LoopStep: owner2 visit4 spans corepass1 and codapass0. Retain current CPU activation quantization, stablefirst-occurrence job grouping, exact native GPU plan/merge including +0.0 rounding, current credit/rollback/source lifetime. Existing mapped X/results can be reused; control payload<1KiB/verifier proposed, not actual allocator proof.

Fresh diagnostic must include senior and all real child roles, W1/W2, visit/pass/credit/request/cachegeneration, per-entry hit/miss and distinct CPU jobs. Current --dump-routing omits child and DONE zeros are not observed counters. Proposed first GPU shadow preserves canonical outputs/callbacks and compares a separate mixed plan + compact descriptor against actual host GpuPlanSink, including pointer/offset/dst/token order and all-hit/mixed/all-miss. Only after shadow/lifecycle tests move to real miss-only execution. No new P19/standalone async or quant cycle. Runtime implementation and GPU proof remain pending.

## I15 adapted GDN: completed exact qualification, canonical integration

Normal candidate ELF `de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a`. Same-ELF OFF/ON/ON/OFF model TG 10454.850→10311.250ms (-1.3735%), verify window 38.251274→37.710152ms. Exact493 tokens and229/263 MTP; both candidates faster than both controls. No PP/TTFT gain claim. Component14–15% is not whole-model speed.

Canonical diagnostic 95fd7c158a89bbef7e182560c78f254221b38672e23d518c0a629453c5ae3626:32 requests; both arms exact15 noncancel committed states (60owner/15tail), outputs/protocol/MTP; STOP/reset/remount and W1/W2 covered. ON captures18 A4+18 AB per width,126 fewer nodes/width. No inactive-PLE exception. Root report serialization was corrected tuple→JSON-array without changing receipts or runtime.

Fresh fixed-parser AgentOps C0/N1: 337.536941→333.919594s to actual tests-pass (-1.0717%). Both3/3, identical full trajectories/final sources/usage/cache/MTP, no bad tool arguments. This is one matched pair, not a general speed estimate. Long gate26 native requests/10 semantic oracles, exact prior outputs/cache/MTP, actual256K and logical393216. Append32/141/405/512/4096 and remount tested at10K; neither256K append nor sustained256K nor full393K is claimed. Boundary memory samples are not transient peaks.

Mechanism: fixed native G1/T1–2 adapted GDN only; grouped four A projections plus exact native BF16 alpha/beta and ordered rank16 correction. QKV/Z B, conv/recurrence, Q8 and output LoRA unchanged. Existing low-rank scratch reused; no new GPU allocation or cross-stream event, no weights merge/requantization. Strict flag defaultOFF, qualified production intends STRATA_LOOP_GDN_ATTENTION_FUSED=1. Existing17 device functions remain byteexact; three new kernels have no scratch spill. Internal verifier tracing/profile takes fallback, so subsequent profiling must prove dispatch.

All-gates bundle SHA `f0042ba885728f129aa711f4723beb6c8b879ec55151dd020920e8fd6073693e`; candidate patch `141fcc04e6c860bc66cdb48cb23413a374ca219ce5989fdc4ccc894b658e2f8c`. Repro and raw gate archives in A/adapted-gdn-i14-*. Root analysis pins: {"adapted-gdn-i14-agentops-v1-root-analysis.json": "77774b6310a3f9bfec0b654079f52cee491cb0df58d6e5513a9d610a740bf283", "adapted-gdn-i14-long-v1-root-analysis.json": "9f504b265967649ed1e270faf5d132c393e75aadc345c3a23563d46436622ed8", "adapted-gdn-i14-model-abba-v1-root-analysis.json": "64aabb8f7641b2f87fab8c8a611a51ed804c576441ff59a47abbb289633bd8ff", "adapted-gdn-i14-state-v1-root-analysis.json": "a43b91450d382d29f4781fc5c9485af1fb6faba95295f0962e6759731ec281e4"}.

Only ten qualified source/probe/contract files and owned goal text are integrated. The13 user goal hunks remain uncommitted and byte-preserved. Actual canonical build/deploy follow separately; production has not switched at this point.

## I15 production закреплён; следующий цикл P17 → P16

Runtime commit `ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a`, main tree `ef3eb6b2cea8060009f7db085f969f20a200d472`, actual ELF `de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a`; canonical build byte-identical to the qualified normal ELF and all GDN component targets/static libraries. Build/source/tree/CPU contract read back; actual production receipt `/home/radneon/strata-rd/ud-loopfast-20261203/deploy-i15-ef72eed8-20261205T114120Z`, boot `cff06aea-3ff4-4c4f-bb04-b6177944335e`, PID at verification `1040997`. Read-only native/server/frontend mounts, authenticated API, unauthenticated401, aliases/reasoning-budget/count_tokens, original context393216 and physical slots4271/4004/3992/3620 verified. No live per-node profiling claim.

Only production semantic env delta `STRATA_LOOP_GDN_ATTENTION_FUSED=1`. Baseline weights, router placement, cache, reserves, MTPW2, independent pass state and API source remain qualified originals. I14 retained for rollback. Production manifest SHA `658def8ba12cbb03e035088cc7bb4e74d7151c7dccadc9393899156b938ecfab`, new lease SHA `c200c194e89a49b2de1fca7042929c0c7fca95c7ac00d6a744674be53d650f10`; four-layer recovery retained.

Matched-ELF C04 ABBA: TG 10454.850→10311.250ms, verify 38.251274→37.710152ms; same493 tokens,229/263 MTP. Fresh exact3/3 AgentOps 337.536941→333.919594s (-1.0717%, one pair). Both3072-token native reasoning intervals also retain identical output/MTP; no broad benchmark estimate or addition to earlier percentages.

Long gate completed26requests/10semantic checks, exact decoded outputs/cache/MTP vs qualified lineage, actual256K. Cold PP and TTFT samples (not paired speed gains):
- cold-10240: PP 22.8018s; TTFT 22.806834s.
- cold-65536: PP 102.3658s; TTFT 102.387788s.
- cold-131072: PP 200.2837s; TTFT 200.307756s.
- cold-262144: PP 407.2355s; TTFT 407.301632s.

Append32/141/405/512/4096 and remount are at10K. Boundary VRAM values are not transient peaks. Full393K,256K append and sustained256K remain unclaimed.

P17 prepared demand recorder leaves canonical sync expert pool/math/graph untouched, writes complete bounded trace only after request drain, and distinguishes routed entries from distinct CPU expert jobs. Next fresh normal/diagnosticOFF/ON run includes full C04 and cap2 C04/I01 for actualW1 inside unchanged MTPW2. Need independent raw input/output/plan/CPU conservation and exact output/MTP before using trace. CPU callback times include observer effects and overlap; not clean throughput. Mixed GPU planner is a separate shadow prototype, not yet runtime win. Preserve PLE, all-hit suffix terminal, generation/cache epoch, STOP/drain and child semantics before removing callbacks/plan waits.

P16 donor source review (ROCm/ATOM@6e752ba080f8b405b7a1ab3730e94090dcac9a48): actual GDNCore spans conv/gates/recurrence/norm and snapshot stages; HCWrite can be linear epilogue. Their256CU/512thread/160KiB-LDS target, F32 MFMA, BF16/MXFP8 channels and altered recurrence reduction order are not gfx906 drop-ins. Reuse task/stage layout, independent-load ordering and sequence-tagged split-phase polls, preserving our exact oracle. Native60CU progress and scratch/rounding need actual whole-block tests. Source blobs verified against pinned Git tree, stored under support/p16-donor-blocks-i15-v1; no code executed from donor.

## P17: измеренный demand I15 и первый physical GPU protocol gate

Fresh `p17-demand-i15-screen-v1` (normal I15 / diagnostic OFF / ON) completed12 native requests:6K warm, fullC04, cap2C04 andI01. Input IDs, native wire, output/cache/MTP and all actual captured graphs independently replayed. BothW1 andW2 execute inside unchanged MTPW2. Original I15 restored and authenticated after lease. Root analysis `artifacts/ud-loopfast-20261203/p17-demand-i15-root-analysis.json`, SHA `541e479b440979b11baaa4907bdd015ed360d82bac165e5a72e9cd2dac865db0`; archive SHA `99fa694fcf820a64438843d8b48d0b5dfc7a02e74599e100050ecae2dd6aa496`.

Actual18144 layer callbacks:5650 all-hit (31.1398%),12494 mixed,0zero-hit;321455 resident /40145 CPU entries =88.8980% resident. CPU entries are35249 distinct jobs. Senior13344 callbacks,30.0135% all-hit and26545 CPU jobs; child-front1500/58.3333%/1192jobs, child-core1950/24.3590%/4499jobs, child-message1350/21.8519%/3013jobs. Only35 of1701 entire owner-visits are all-hit, but684 visits have all-hit prefixes and423 have all-hit suffixes. Thus bypass must be per layer, with independent PLE and terminal publication even when no CPU callback occurs.

Diagnostic sums:callback3347.1365ms, plan41.6320ms, actq59.4080ms, jobs10.9907ms, worker run3231.3158ms. These overlap GPU work; they are not additive critical-path savings. Trace serialization after TG increased native DONE wall; this is not a clean performance benchmark. Prior595ms exposed plan-wait is a hypothesis budget, not a promise to remove all CPUrun_ms. Existing canonical plan publication already lets resident experts overlap CPU jobs.

Physical shadow component `p17-shadow-i15-component-v1`, actual gfx906 GPU2/0000:0b:00.0:45 records,13direct/12changed-input same-address graph cases,10negative,3publication-order and2abort/wake/drain cases. Max20 distinct all-hit groups forW2 added by root. Plan order, duplicate expert acrossW2 rows, empty/allmiss, invalidID/slot/duplicate/epoch/span, stale seq before payload, own sequence release/acquire and guard regions checked. Root analysis SHA `f2ba086c59bd9d8ca1bb3083a1e1cc024e02f914d5d490715fcdfd2b5e0d4add`; archive SHA `992426102f56eba4398807e010008249f55627ace7ccc034f94aed9c0879d17e`. This is synthetic integer metadata on real GPU, not model arithmetic/state/AgentOps/performance qualification. Lease/job0 and actual I15 restored.

Shadow source build packet `p17-shadow-i15-runtime-v2`: normal ELF `388d693b052b2cd088fd6aa8d60799cced10e5ae02d15419579645ba1ff6daad`, probe `d6c37dd7871559105898a34fd84ce0f9b4cbcc2626b5c777f914359295d0e8cd`. v1 CMake rejected `//` markers; root v2 changes them to `#`. Both v2 targets compiled, but original narrow archive gate retained exit1 for two extra header-dependent objects. Independent actual ISA audit resolved it:226 old kernels have unchanged resources,225 code bodies byte-exact; one GDN commit debug path only has two PC-relative string/printf relocation literals. No changed compute opcodes. New planner17used/20allocatedVGPR,60SGPR,160B LDS,0spills. Separate review.exit0 closes this gate without rewriting build.exit1. Build receipt SHA `1627dd237647d6a658d48ceddc838947eef9e77f1e3011df37eb9ceba95b8546`; relocation review SHA `0eeda8c13703382456404aef34b2ed001530381d0087a4a50a29d3eccaa3ed80`.

Now `p17-shadow-i15-model-v1` is a matched normalI15 / same-shadow-ELF OFF / ON screen, manifest `56ea15370e33ec8471518a433ff5fcd7f8f9784a47005de2ba91e2e32eb54a19`. It must demonstrate real defined-plan parity across nine verifiers, W1/W2, exact responses/cache/MTP and natural drain before its foundation is used for full miss-only execution. Full prototype stays outside main until measured benefit and actual model/state/E2E qualification. Two implementation risks recorded for measurement: collecting PLE before a ready L0 CPU miss, and redundant system publication of a device-private descriptor. Next P16 remains whole-block specialization after P17, not another orchestration-only branch.

## P17 full miss-only: корректный execution, отрицательный первый speed gate

Shadow model завершён:18144 actual GPU plans совпали с canonical CPU plans,12 native replies/cache/MTP exact,1701 owner visits. Но dual-path shadow увеличил C04 TG10354.1→12004.1ms (+15.94%); это diagnostic overhead, не результат full execution. Root analysis SHA `4ae74f6c5588f2f43402d87e5f7c6f53132e83ec6ac16ede0d53bafa074b9692`.

Full prototype `p17-miss-only-i15-runtime-v3` заменяет canonical plan/ACK: private GPU plan, original grouped GPU hits, CPU только для stable compact misses с исходным FP32→native activation quant и synchronous original pool. All-hit не вызывает CPU pool. PLE и terminal независимы от miss count; отдельные generation/epoch/owner/pass/slot tags, прежние commits/rollback/credits. Source review не обнаружил нового достижимого lifetime defect в ограниченном I15 caller; произвольная API reentrancy не квалифицирована. First build v1 failed on missing forward declaration of existing now_ms; v2 compiled but archive gate found4 unnecessary header dependents. v3 fixes declaration and removes comment-only common-header edit; actual build0, only verify/expert_source engine objects and native_bf16/verify GPU objects differ.210 previous GPU kernels:209 byte-exact; one GDN commit debug path differs only two PC-relative message/printf literals, resources exact.8 new kernels spill-free. Normal ELF `5d1079be545678c778ef75953b8799180966edd821ac25756ecd43787b89de85`; root ISA review SHA `984dd381692db885587e0088b984a43b6db29cf8d6e3d23c4a1b15b231275675`.

Actual `p17-miss-only-i15-component-v1`: original L12 GU18/D20 andL24 GU18/D6 bytes, each75 full-word CPU comparisons plus30 rejected invalid cases; tasks0/1/2, W1/W2, role-view/blob paths and first-occurrence job order. GPU2/gfx90612direct+12 changed-input graph cases,4 error/drains, independent all-hit PLE and24 timing records. Source/guard checks pass. Three-layer protocol-only event medians all-hit0.277040ms, one-miss0.414000ms, three-miss0.669360ms; synthetic X/CPUfill, no expert compute, no speed claim. Root analysis SHA `cc8dbbc0b1a564a8cd9d28c8d529a8f5d27477739008f8fb09b94a48036ba9a3`; archive SHA `fe90367cf216f1df0a9c38c43c725498cb5d652c5b81b52e2a8f7723eea04718`.

Actual model screen `p17-miss-only-i15-model-v1` completed normal I15 / same candidate OFF / ON,12 requests. All output IDs/cache/MTP exact; same493 C04 tokens,229/263 acceptance. Full path terminal counts equal fresh demand:18144 visits,5650 all-hit callbacks eliminated,12494 mixed,321455hit/40145miss entries,35249jobs. W1 calls128/W2calls18016. Non-transport graph compute counts exact. C04 TG:normal10308.9,OFF10307.3,ON11628.0ms; same-ELF observed slowdown **+12.8132489%**. C04 native wall12631.646929→13952.368476ms, PP2323.5ms in both. W1C04 40.4→43.7ms, W1I01 40.6→44.1ms. Single matched screen, not ABBA/AgentOps/state/long qualification. Root wire replay analysis SHA `ff394c40929d9f51f445336e752b62dbcbf3079d214c5532caa85d7a29b9bfd5`; archive SHA `7df797e66b1c0bb7e85202b2e15fa70b688388d3c90ed62d87372213ab33e170`. Job/lease0, actual de30 I15 and authenticated idle restored, PID1091014 at receipt.

Следующая проверяемая причина: новая реализация всё ещё читала mapped control на каждом layer, system-published device-private descriptor, а80 consume CTAs читали host abort даже при all-hit. Root v4 snapshots control once/window after acquire; adds a separate private integer planner with all existing bounds checks and no host publication; finite all-hit counter/+0 work avoids host reads. Miss/error publication, result/PLE abort waits, terminal abort and actual drain retain previous semantics. This is a hypothesis under independent review/build/component gate, not a qualified speedup. Do not weaken real wait/commit/rollback lifetime to enable it. P16 follows after this bounded mechanism test.

## P17 v4: фактическая причина регрессии; P16 перешёл к GPU

Private control/all-hit v4 прошёл actual CPU/GPU component ABBA. Трёхслойный synthetic protocol: mean-of-arm-medians all-hit0.276159994→0.204240248ms (−26.0428%), one-miss0.41268→0.347839989ms (−15.7119%), three-miss0.675880000→0.640360505ms (−5.2553%). Оба новых повтора быстрее обоих старых. Это сравнение с медленным v3 transport, без expert compute; не выигрыш над I15. Component root SHA `9be8f46276d84c8ef591233e43d853b23223e6a8c03a965b38d2737f6b56123a`.

`p17-miss-only-i15-model-v2`: original I15 / v4 OFF / ON,12 actual native replies exact; те же493 C04 tokens/229 accepted из263. Все18144 layer visits,5650 all-hit,12494 mixed,40145 miss entries/35249CPU jobs совпали с demand. C04 TG10332.3/10335.0/11454.4ms: **+10.8312%** same-ELF regression. PP2316.6→2341.1ms, native wall12652.414525→13796.314923ms. State/STOP/AgentOps gate не запускался на проигравшем кандидате. Root SHA `53db6a9be176e638030c3758c12f126debd953f705ba9082b2676a7b4a6499f1`; archive `865c4197301df4c2d271870c09961b27b4fbcc6f569112c2ce1e89ea5b9aa8cd`.

Далее проведён **реальный external OFF/ON rocprof** `p17-miss-only-i15-profile-v1` на том же ELF85f99f, с I15 A4/AB ON в обоих arms, без внутренних profile flags. Warm6144; before/traced/after C04 и W1-I01,14 native replies exact, graph compute counts сохранены. Clean C04 OFF10341.1/10345.7ms, ON11441.8/11457.6ms: средний regression **+10.6957%**, воспроизводит screen. Observer overhead OFF+13.7237%, ON+10.3094% — traced throughput нельзя выдавать за clean.

По traced C04 (CLOCK_MONOTONIC, все decode launch/API correlations найдены; SDK не даёт отдельный dropped counter): window11761.534407→12628.795231ms. Delta867.260824ms раскладывается на compute union+187.140109, exposed noncompute union+627.452188, idle+52.668527ms. Это union accounting, не сумма inclusive kernels.

Основной новый источник расходов — **private GPU planner, сериализованный в lane0**:18016 вызовов, p5062.24µs, inclusive sum1115.077ms, union1097.970ms,682.107ms без другого compute. Miss publisher p5034.72µs, inclusive485.387ms,309.005ms без другого compute. Source/ISA показывают nested serial LDS scans/offset reads и цепочку scalar metadata `load→wait→volatile store→wait`. На каждый layer GPU исполняет маленький последовательный CPU-подобный алгоритм; сам факт переноса plan на GPU не делает его быстрым.

Новый consume80CTA: p5022.4µs/p95646.72µs, exposed1464.771ms. В старом пути два wait суммарно exposed1491.943ms плюс vector row-copy111.059ms. Поэтому считать consume единственной причиной ошибочно. Есть дополнительный след вмешательства в compute: identical-count Q6K W2R1 sums521.975→985.650ms при почти неизменной median7.68→7.84µs; это long-tail/overlap observation, не доказательство bandwidth причины. CPU original senior run2440/2441→2413/2424ms; изменение CPU арифметики регрессию не объясняет.

Следующий узкий discriminator: one-wave parallel validation/grouping/address preload с прежним canonical first-occurrence ordering и parallel defined-field miss metadata publication. Сохраняются error bits, generation/epoch/owner/pass/slot, каждый producer fence до release(seq), PLE/terminal/abort/commit/rollback. Старый mapped planner и v4 frozen packet не менять. Параллельная реализация пока не собрана/не квалифицирована; ожидаемый выигрыш не прибавлять к результатам. Raw profile archive41249723B SHA `8d4848d8d6e5826f0b7c87f0c0a078f56b5e561461aa111212170c84933c831d`; root analysis SHA `d7bd558defdad1958b907442ad90d73acf72fecbd74318e4c70113541d94e0d5`. Job/lease0, actual I15 restored PID1110931 at receipt.

P16 component-only prototype построен поверх canonical I15: original L16/L38, I15 A4/AB ON в обоих arms, head-local conv/L2 + original RG4 recurrence/norm/gate + exact Q8, whole-attention13→11 nodes. Source сохраняет FP32 journals/state/history и keep0/1/2. Conv work1.8×; это измеряемый tradeoff, не гарантированное ускорение. Actual build0 за26.35s, Release CPU contract2positive/17negative. Engine/prefill/spec archives byte-exact I15, изменён только verify_kernels object.75 из76 старых kernels byte-exact; у commit debug kernel только два PC-relative message/printf literals с доказанными одинаковыми targets. Новый kernel90 used/92 allocated VGPR,54SGPR,7216B LDS,0spill/private, wave64; прежняя recurrence также allocated92VGPR. Probe ELF `a8d3a93eb42cf9db856604cc74edd794edf07b1a2d7e93bba82709048c937be5`. Root ISA SHA `5ba3b52cc205b4e5620686020b3d383260b23ad2ef94ae6b9800924fd86a838d`. Actual component lease `p16-gdn-core-i15-component-v1` launched; hardware correctness/performance pending at this checkpoint. No serving integration/deploy from P16 or P17 yet.

## P16: strict GPU exact после исправления реального FP32 rounding; P17 parallel discriminator

P16 v1 и diagnostic v2 остановлены strict comparator до timings. На первом nonzero L16/W1: Hb91/10240 words, затем Y176/6144, Out90/2560 и OutLow11/16. Zero input прошёл, что подчёркивает необходимость ненулевых fixtures. Source expressions выглядели одинаковыми, но actual gfx906 ISA исходной conv/L2 использует rounded square для peer shuffle и FMA собственного square + первого XOR16 peer. Условное `rg<2 ? cv*cv : 0` в новом kernel выключало contraction и давало отдельные mul/add. Исходные значения менялись на 1ULP, затем расходились recurrent output. Это не устраняется tolerance.

Root v3 явно восстанавливает исходный `fmaf(cv,cv,shfl(square,16))`, затем прежние XOR8/4/2/1 additions. Actual ISA подтверждает FMA.75 из76 исходных kernels byte-exact; у одного только прежние два debug-relative literals. Новый kernel90used/92allocatedVGPR,7216B LDS,0spill/private. Engine/prefill/spec byte-exact I15. Probe ELF `271bff3ee9b0dcb2fe173064c1e883c85cc0b5d48e178df6ad4a7c2350d048c5`. Root ISA SHA `80cefef1855ee1260cf70199fe658389a9da9a38e8b5388bbdba4f598d3954d5`.

`p16-gdn-core-i15-component-v3`, run `mtp-serve-run-20261205-161647`: **strict actual GPU PASS**. Original L16/L38 payload + synthetic X/state/history;12 direct,24 changed-input graph,30 keep0/1/2 commits,6 dispatch+17 core decline checks, canaries/source immutability/natural cleanup. Whole-attention13→11 actual graph nodes при I15 A4/AB ON в обоих arms. Job/lease0; authenticated actual I15 restored PID1134216.

ABBA+BAAB по64 whole-attention blocks/interval, mean event time per block: W1 direct191.034965→186.724350µs(−2.256%), W1 graph188.111834→185.973082µs(−1.137%, samples overlap); W2 direct210.328713→206.315580µs(−1.908%), W2 graph204.457458→201.114334µs(−1.635%). Все четыре W2 candidate intervals быстрее всех controls. Это компонентный эффект; нет model/AgentOps/long claim. Для18 adapted visits расчётная экономия только60.176µs/window, до влияния scheduling; это оценка, не измеренный E2E gain. Повторный Q/K conv и L2 в head-local core увеличивает conv work1.8×, частично съедая снятые launches.

Root analysis SHA `dfdbe3bc9f2707635466fd84e9bd0d4c732cd30461141855a4a15eb6d30cae77`; raw archive106751B SHA `9b23db9de1af6b0852975cda29a201a32c2f39d64535fbd73a9dcb262c37880a`. Провести один более дешёвый P16 discriminator: существующий compiled recurrence `<true,true>` пишет Q8 в epilogue, original conv остаётся,13→12 nodes. Не включать global STRATA_QFUSE: он одновременно меняет HC/qcnt/self_commit. Возможный serving gate только на уже admitted adapted G1/T1–2 owner visit, с FP32 Y для GdnOut LoRA и `il_ready=false`. Сначала actual component, затем integration только при измеримом потенциале.

P17 parallel private packet прошёл source review: one-wave stable first-occurrence grouping, independent checked offsets, прежние error bits/order, parallel defined metadata word stores; system fence каждого producer перед barrier/release. Mapped planner, consume80CTA, PLE/terminal/abort/drain и CPU/engine не меняются. Host ordering/error38 + byte footprint6 + schema positive12negative; это не GPU qualification.17 новых actual GPU oracle cases будут сравнивать private planner с неизменённым mapped в том же бинарнике. Source packet SHA `a1064984f0768af07fb5bb7ad208ddb63359dc122f838887e472799c174918d7`.

P17 v5 HIP compile завершился, но root postbuild invariant ошибочно требовал byte-exact CPU-probe ELF, который статически линкует изменённый GPU archive. Actual readback доказывает CPU-probe object SHA074de52f... и engine archive37f82eee... одинаковыми v4/v5, GPU member delta только verify_kernels.cu.o. V5 остаётся failed build receipt(exit1), не подменяется успешным. V6 повторяет те же source bytes с правильной object-level проверкой; actual build/component ещё pending на этом checkpoint. Никаких P16/P17 изменений в production.

## P17 v6: сильно быстрее предыдущего прототипа, но ещё +3.91% TG к I15

Фактическая v6 сборка прошла с object-level invariant: CPU-probe object и engine archive byte-exact v4; kernel archive меняет только verify_kernels.cu.o.209 старых GPU kernels byte-exact, оставшийся GDN debug kernel имеет только два проверенных relative literals; из9 P17 kernels изменены ровно private planner и publisher. Остальные7, включая waits/consume/PLE/terminal, byte-exact v4. Новый planner1596B/12allocatedVGPR/noLDS/noSpill; publisher860B. Actual ISA подтверждает stores всех producers → system fence → CTA barrier → thread0 release. Independent review SHA `761ff28c1a23d49a9ddaef2866fdd7db85c6dbe162b5d21c96eac4bb595338bd`.

`p17-miss-only-i15-component-v3` actual v4/v6/v6/v4 ABBA: CPU original L12/L24 по75 exact+30negative; новый GPU дополнительно17 private-vs-unchanged-mapped oracle cases с precise error bits/poison,12direct/12graph/4drains и defined-field publication. Трёхслойный synthetic protocol mean-of-arm-medians: allhit0.204680→0.073280ms (−64.1978%), one-miss0.351600→0.192560ms (−45.2332%), three-miss0.629360→0.440400ms (−30.0242%). Оба новых повтора быстрее обоих controls. Эти цифры не включают expert compute и не сравнивают с production execution. Root SHA `65562e7503758f0d6c7b70d516146398ecd5032c198192ae4d58bb53e2363c30`; archive63358B SHA `8a1c5ed41f242088d0621f987b292e756718d1d7eca1b492a8f45c320807beb2`.

`p17-miss-only-i15-model-v3`, actual I15 / v6 OFF / ON,12 native replies exact по outputs/cache/MTP, прежние nontransport compute graph counts. Same18144visits,5650allhit,12494mixed,40145missentries/35249CPUjobs. C04 same493tokens/229accepted из263: **OFF10298.6→ON10701.2ms, +3.90927% TG**. Убрана большая часть прежних10.7–10.8% regression, но это ещё проигрыш I15. No state/STOP/AgentOps/long qualification и no promotion. Normal candidate ELF `47eb0f05b1a41e42d90d5d4800c52552d04176704be925a7333207e86c70e2ae`. Root SHA `a17d3d7c6661a5df1733f79a43e58cb0a5f37ae3a422151371a8e4724aaa2a5f`; archive164420B SHA `94d3c82ee7e34f7cecf8168fd4e9cc70ab554eb77219acaae44a56fb5fcfc9ee`. Job/lease0, authenticated I15 restored PID1154756.

Начат `p17-miss-only-i15-profile-v2`: новый actual external OFF/ON на v6, прежний7request before/traced/after protocol с observer accounting. До его результата не объявлять80CTA wait причиной остаточной regression: exposed wait включает настоящую CPU работу, а старые Q6 tails лишь указывали на возможное interference. Бounded следующий discriminator может уменьшить polling CTA count, сохранив acquire/barrier/abort-zero, либо специализировать row copy, если новый профиль это оправдает. Без новых speculative credits/W3 или изменения expert math.

P16 q-only также actual strict PASS12direct/24graph/30commit, original L16/L38 + synthetic X/state,13→12 nodes. Existing Q=true recurrence, original conv, global QFUSE0 и HC неизменны. W2 graph203.614935→201.961808µs(−0.81189%); W2direct−1.03098%; W1graph−1.40729% с overlapping samples. Потенциал18 admitted adapted visits≈29.756µs/window (около0.08% от37.7ms), full-core≈60.176µs(около0.16%); это Amdahl estimate, не model measurement. Оба P16 варианта сохраняются как exact prototypes; serving integration пока parked из-за малого потолка. Root SHA `4a5fedf9a6291e25002fcf4dbf28e0cfdb05b372bedc11e18bfee962c7d14ed7`; archive106655B SHA `90d4fa845083cd790c04455b7651e8117c0c468d00cc0d62affad80b2aba986f`. Production configuration и weights не менялись.

## Завершение ограниченного раунда P17/P16 — production I15 сохранён

### Свежий профиль P17 v6: ускорение planner не стало ускорением модели

`p17-miss-only-i15-profile-v2` завершён:14 actual native replies, outputs/cache/MTP совпали. Clean C04 before/after means: OFF10337.60ms → ON10743.55ms, **+3.92693% TG**. Профайлер добавлял13.77% и15.41% соответственно; его время не используется как clean benchmark. Traced decode wall11759.747→12397.524ms: compute union+257.961ms, exposed control union+207.656ms, all-GPU idle+172.160ms. API correlations без missing/unmatched entries; SDK не предоставляет здесь explicit dropped-record counter. Нет hardware HBM/PCIe counters.

Private planner после parallelization:18016calls, p50=10.72µs, exposed119.976ms; publisher p50=21.28µs, exposed182.657ms. Consume80CTA inclusive3114.994ms/exposed1593.683ms включает реальную CPU expert работу. Старые wait+copy имеют combined exposed union в пределах1473.423–1584.440ms, а не сумму, которую можно бездумно вычесть из task wall. Small Q6 W2/R1 сохранил counts/shapes, но p9539.04→54.56µs и inclusive sum+459.599ms; это основание проверить interference, не доказательство его причины. Root analysis SHA `f0daf1659ffc3a38fe4472485d05f9f203ed9ae503068f7c58f39067a7d1fb63`; archive40780418B SHA `a2f1252e1602344fdd901a8c7bfcf0ac902a6e4d23e2f257ebb992a66765dbe6`.

### Единственный host-grid discriminator80→16 — отрицательный

Runtime v9 меняет относительно v6 ровно host launch grid consume80→16, threads256. Actual GPU bundle побайтово идентичен v6; engine archive и CPU/GPU probe objects идентичны. Kernel bodies, float arithmetic, acquire/abort-zero/drain протокол не менялись. Normal ELF `b9f01955783e75b239f5f453a7fa043ba11422a151060770cb0ab46ff9c76b17`, root actual ISA review SHA `b6c4e7292591d511b29a9a7ac536427e50c4809cd16586821933e4c1d66ae45f`. Промежуточные v7/v8 компилировались, но post-build tools завершились exit1: отсутствовал import path, затем имя ELF класса перекрыло SHA-строку при JSON serialization. Оба failure receipts сохранены; GPU на них не запускался, checks не ослаблены.

Actual component v4: оба оригинальных CPU слоя прошли75exact/30negative, все GPU17oracle/12direct/12graph/4drains прошли.80/16/16/80 synthetic protocol ABBA: allhit0.07348→0.07516ms (+2.286%); one-miss−3.301% с overlapping samples; three-miss0.44768→0.42508ms (−5.048%, оба16 ниже обоих80). Этот component не включает concurrent expert compute. Root SHA `53899a53879b33174add92c7e294af8dd913b6f18ffef7b505dedfbe0c7bec94`; archive63419B SHA `fceea883e02baf998c4d4f0cf2bfb3b5a5eebb801f30489bab82b6712db4857d`.

Actual model v4: **I15 /80 /16 /16 /80 /I15**,24 native replies. Все outputs, cache, MTP и nontransport graph counts совпали. Каждый P17 arm:1701generations,18144visits,5650allhit,12494mixed,40145missentries/35249CPUjobs; C04 same493tokens,229accepted/263offered. Decode TG:

- I15 bookends10329.7/10299.8ms, mean10314.75ms.
-80CTA10684.0/10730.1ms, mean10707.05ms: **+3.80329% к I15**.
-16CTA10901.7/10875.9ms, mean10888.80ms: **+1.69748% к80CTA и +5.56533% к I15**.

Control80 drift+0.4315%,16 drift−0.2367%,I15 drift−0.2895%; оба16 хуже обоих80. PP/TTFT практически не менялись. Native C04 wall16 хуже80 на1.4124%, хужеI15 на4.5352%. Не объявлять C04 speed screen доказательством правильного AgentOps: это один фиксированный diagnostic trajectory. Новых committed-state/STOP/AgentOps/long gates для проигравшего P17 не запускали. Root raw replay SHA `321b67751d6a8085a8134f8928384a117582d936db4d9330f3eb520a21765264`;150-file archive267505B SHA `2a79880209ea37067ef0132545c63b02bf09deab7d069a8654b1d2af3fcd80c9`.

**Решение:** P17 не продвигать. Снижение CTA-count не подтвердило ожидаемый выигрыш и не оправдывает перебор8/4/1. Новый GPU planner/publication и mixed-path coordination всё ещё добавляют работу на критический путь; skipped all-hit callbacks сами по себе недостаточны. Долю конкретной причины оставшихся compute tails без следующего изолированного исследования не считать доказанной. Row-specialized consume остаётся source-reviewed идеей, не измеренным ускорением; новый такой цикл здесь не запущен.

P16 whole-core и q-only сохранены как строгие component prototypes на последних qualified arithmetic: W2 whole-attention graph−1.6351%/−0.8119%, приблизительно60.18/29.76µs на18 admitted visits, около0.16%/0.08% от37.7ms verify window. Это верхняя оценка из компонента, не E2E gain. Их новая serving integration/AgentOps не выполнялась. Настоящий широкий выигрыш уже включён в I15 (A4/AB,126nodes removed per width); продолжать маленькие GDN fusions бесконечно нецелесообразно.

### Итоговые квалифицированные показатели I15

Same-ELF OFF/ON GDN ABBA: TG10454.85→10311.25ms (−1.373525%), verify38.25127→37.71015ms (−1.41465%), native wall−1.10576%. TTFT2328.183→2330.455ms (+0.0976%): дополнительного prefill gain I15 нет.3 реальные checkout→patch→tests-pass задачи: обе3/3,337.536941→333.919594s (−1.071689%), идентичные trajectories/final sources/cache/MTP и0tool argument errors. Это одна парная серия, не статистически квалифицированный универсальный процент. Два3072-token AgentOps участка дают47.96 и46.64tok/s; sustained256K этим не проверен.

Новый long gate26requests/10semantic oracles дошёл до262144. Cold KV-prefill после загрузки модели:10240tokens22.8018s (449.09tok/s),65536tokens102.3658s (640.21tok/s),131072tokens200.2837s (654.43tok/s),262144tokens407.2355s (643.72tok/s). Соответствующий native TTFT22.8068/102.3878/200.3078/407.3016s. Cached append на10K:32→1.0354s,141→2.4010s,405→3.8793s,512→4.3800s,4096→15.4550s; remount32→1.2947s. Не переносить эти append цифры на256K. Полный393216, append256K и sustained256K не квалифицированы; пиковый transient VRAM здесь не измерен.

Root qualification `A/i15-release-preparation/qualification.json` и четыре pinned root analyses содержат исходные проверки. Последний actual identity: `A/final-rnd-i15-v1/FINAL_PRODUCTION_STATUS.json` SHA `0e4d8faa7aefe89242a56db2d082471e01d5f6a2b4a2bd6123cf339d4018d4bb`; final state SHA `3555ca7e831c640d8400de86a17b31098c7a2941cd652307ef620df67729505f`. Job/lease0, PID1180287, actual de30a73d, healthy/loaded/authenticated/idle, read-only Python/native mounts, restore smoke и отсутствие lab containers подтверждены. Production I15 сохранён; этот commit изменяет только живой документ цели. Итоговые исходники и raw receipts находятся в `/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203/`; delivery archive имеет отдельный receipt и не считается загруженным на Drive без фактического upload confirmation.

## 2026-12-05 — копия пользовательского запроса продолжения T1

Исходный запрос сохранён ниже с нормализованной Markdown-разметкой. Active scope выше остаётся приоритетным; текущие измерения — в живом состоянии и последующих receipts. SHA256 отдельной копии: `24f3e9e09ba45b1644910a7720342c0b66e5eb8857d865b6d9003c184bd8539d`.

# Продолжение R&D — GCNStrata / UD Dynamic 3.1 / stock T1 / gfx906

## 0. Смена вектора работ

Останавливаем дальнейшую оптимизацию LOOP T2, откладываем её, все наработки сохраняем как доноров.

**Новая цель — взять актуальный I15 как донор оптимизаций и развивать обычный T1 inference path на нынешних весах UD-Q3_K_XL Dynamic 3.1. Разгоняем prefill и decode до максимума.**

Не откатываемся на старый runtime, не возвращаем Q4_0 TigerGlass/B3 веса. Используем текущую кодовую базу GCNStrata, текущий UD backbone, HC194 BF16, INT8 KV, native MTP.

T1 это обычный stock inference, 48 слоёв, без LOOP adapter, Slider LoRA, cross-pass mixers и повторного прохода. Не путай T1 с MTP width1.

T2 — PARKED, не удаляем его код, не теряем наработки, просто перестаём тратить на него вычислительные ресурсы.

## 1. Восстановление контекста

Подключись к nc-lab через SSH MCP.

Рабочий репозиторий: `/home/opencode/ai/GCNStrata-ud-loopfast-20261204`.

Репозиторий с артефактами, исследованиями и бенчмарками: `/home/opencode/ai/strata-mi50-lain`.

Главный документ цели: `/home/opencode/ai/GCNStrata-ud-loopfast-20261204/docs/goals/2026-12-03-ud-loopfast-t2.md`.

Несмотря на старое имя файла, цель уже переписана под T1.

**Сначала прочитай первые 15 строк и секцию `User scope override — UD Dynamic 3.1 stock T1 / I15 transplant` (около строки 3450).**

Именно эта секция имеет приоритет над всем историческим документом. Не воспринимай старые pending задачи T2 как актуальные инструкции.

Изучи последние коммиты, git status, фактическое состояние worktree. В документе цели есть незакоммиченные пользовательские изменения, не потеряй их при rebase/reset/checkout.

### Атом контекста A — текущий runtime

Последний qualified runtime:

- Commit: `ef72eed8cf764cc9f1d6b836504dfc3d4ec60c8a`.
- I15 ELF SHA256: `de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a`.
- Последний документирующий коммит: `9ea8f0f8`.

Production на момент передачи контекста ещё I15 T2. T1 пока не развёрнут и не измерен. Не принимай этот snapshot на веру, проверь live state.

На MI50 (amude): `/home/radneon/strata/releases/gfx906-ud-loopfast-i15-ef72eed8-20261203`.

Артефакты аппаратных экспериментов: `/home/radneon/strata-rd/ud-loopfast-20261203`.

Используй уже настроенный SSH маршрут до MI50 через nc-lab и существующий lease/recovery protocol.

### Атом контекста B — завершённый R&D

На nc-lab обозначим: `A=/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203`.

Прочитай:

- `$A/final-rnd-i15-v1/REPORT_RU.md`.
- `$A/final-rnd-i15-v1/README_REPRODUCE.md`.
- `$A/final-rnd-i15-v1/FINAL_PRODUCTION_STATUS.json`.
- `$A/final-rnd-i15-v1/production-config.json`.
- `$A/i15-release-preparation/lease-i15.sh`.

Полный архив предыдущего R&D: `/home/opencode/ai/strata-mi50-lain/artifacts/gcnstrata_ud_loopfast_t2_i15_gfx906_rnd.zip`.

Не надо читать весь архив сразу. Используй его как базу знаний и доставай конкретные receipts, исходники и патчи по мере исследования.

### Атом контекста C — исторический быстрый T1

ОЧЕНЬ ВАЖНО: не бери за целевой ориентир старые ноябрьские UD benchmarks 1153 PP / 57 TG.

На нашем стенде уже был значительно более быстрый обычный T1 runtime, B3 V8.

Прочитай: `/home/opencode/ai/strata-mi50-lain/artifacts/prod-bench-20261130/README.md`.

Рядом лежат `summary.json`, `prodcheck-20261130.jsonl`, `http-results.jsonl`, `prodcheck-20261130-engine.log`.

V8 commit `2dcd45be` является предком текущего I15. Кодовая база уже содержит эти наработки.

Фактические исторические показатели B3 V8:

- 64K prefill: 1795 t/s.
- 128K prefill: 1759 t/s.
- 256K prefill: 1902 t/s.
- 384K prefill: 1887 t/s.
- HTTP prefill 125087 tokens: 1984 t/s.
- HTTP sampled decode: 84–96 t/s.
- Native greedy aggregate: 108,67 t/s.
- Native instruct C01–C08: 111,24 t/s.

Это наши аппаратные результаты, но на другом quant/backbone и placement. Используй их как ориентир архитектурного потенциала, а НЕ как доказанную скорость UD.

Задача восстановить этот уровень и попытаться превзойти его на текущем UD 3.1. Ориентир R&D — 2000 PP / 100 TG, дальше прощупываем потолок.

## 2. P1 — немедленно получить фактический T1 baseline

Не начинай с недельного source RECON.

Тебе нужно как можно раньше получить реальный T1 inference на текущем I15 и понять, что у нас по скорости, residency, MTP и bottlenecks.

В `src/program/generate.cpp` есть обычный serving path, отдельный от LOOP.

Изучи `loop_serving`, `loop_lab_on`, `--loop-adapter`, обычный multi-GPU verifier, обычный prefill pipeline.

Для T1 убираем `--loop-adapter`, не используем `STRATA_LOOP_LAB=stock` вместо нормального production inference.

**Нельзя просто убрать adapter и оставить все I15 env flags как есть.** Некоторые имеют жёсткие T2-specific guards.

Отдельно проверь `STRATA_UD_FOREIGN_PLE_KEY_LATE`, `STRATA_GFX906_SKIP_UNUSED_GEMM_WS`, `STRATA_UD_UNUSED_ROPE_TABLE`, `STRATA_HC_BF16_N4_SHORT`, `STRATA_HC_BF16_N4_DIRECT_SHORT`, `STRATA_LOOP_GDN_ATTENTION_FUSED`.

Не снимай guards вслепую. Разбери зависимости и перенеси механизм туда, где он корректен для T1.

Начальный control:

- Current I15 ELF и нынешние native UD weights.
- Четыре gfx906 MI50, 16 GiB каждая, wave64.
- INT8 KV, resident32768.
- Configured393216, рабочий контекст256K.
- Split10/23/36 как стартовая точка.
- PP4096.
- MTP W2.
- Static placement.
- Без speculative pipeline на первом изолированном control.

Далее сравни с восстановленным обычным быстрым T1 path.

Сделай замеры:

- Cold prefill 4K/16K/64K/128K/256K.
- Decode на коротком, среднем и длинном контексте.
- 256/512 output tokens и sustained reasoning/coding.
- Cached append32/97/141/405/512/4096.
- TTFT, remount, prefix reuse.
- MTP acceptance и effective window latency.
- Фактический VRAM ledger, resident expert slots, CPU misses.

Не меряй только удобные synthetic prompts, нужны реальные AgentOps workloads. Сначала baseline, после уже оптимизация.

Как только T1 проходит квалификацию, закрепляй его как новый production baseline. Не жди завершения всего R&D ради первой выкладки.

## 3. P2 — восстановить быстрые пути обычного T1 и перенести наработки I15

Изучи `docs/MULTI_GPU.md` и `docs/goals/2026-11-29-qwen38-cpu-assisted-page-major-qsa-prefill-v8-gfx906.md`.

В первую очередь посмотри на существующие `--pipeline-windows 2`, `--spec 6 --mtp-max-t 2`, `STRATA_KNOWN_PP4`, `STRATA_PENALTY_PW2`, `--prefill-pipe`, PP8192, `STRATA_GFX906_SCORES_LONG`.

Не путай capacity verifier с количеством MTP drafts.

Часть наших старых T1 оптимизаций могла оказаться неактивна после перехода на UD/LOOP. Проверь фактический dispatch по профилям и counters.

В I1–I15 уже есть mixed UD execution/CPU role views, signed Q6_K W2, BF16 router/indexer W2, direct resident UD MMQ, Q5 down LDS, устранение пустого PCIe staging, memory lifetime optimizations, HC short-prefill scratch reuse/direct N4, conversation snapshots/prefix reuse, исправления reasoning/tool parser.

Используй их. Не пиши второй комплект тех же kernels.

I6 mixer stack и I15 adapted LoRA GDN не надо переносить буквально, в T1 соответствующей работы больше нет. Забираем оттуда подходы к fusion, ISA и exact arithmetic, а не ненужные вычисления.

Пересними T1 routing demand, поскольку Slider и T2 меняли distribution экспертов.

Проверь баланс четырёх owners, cache placement, CPU fallback и размер PP batches. Старый T2 placement не считать оптимальным для T1.

Полная residency не самоцель, если можем выжать больше performance из partial residency — делай это.

## 4. P3 — профилирование и доноры

Основной профит будет не от чтения README доноров.

Во время планирования ТЕБЕ нужно проводить профилирование, писать временные низкоуровневые бенчмарки, проверять гипотезы на реальном железе.

Код донора это только треть дела.

Нужны actual kernel timings, critical path, HBM traffic где доступно, launches, synchronization, wave occupancy, VGPR/SGPR/LDS, spills, CPU/PCIe overhead, graph dependencies и реальный E2E.

Не складывай пересекающиеся kernel timings и CPU waits, не считай всю длительность wait kernel устранимой.

### Донор 1 — QEngine

QEngine 1.7.1, MIT: https://github.com/bpx03/QEngine/tree/e836bdde4a01b9ba957234b451ad4d9ba0a3a237

Прочитай https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/docs/advanced.md и https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/src/flash/flash.cu . Дополнительно `flash_kernels.cuh`, `flash_pfq.cuh`, `flash_pp.cpp`.

QEngine уже исследован, в текущей цели закреплены три направления.

**QEngine-A — Miss-only prefill staging + transfer coalescing.** Начинай с `Worker::pfs_plan()`, строки3961–4016, `FLASH_PF_STAGE_SKIP`, `FLASH_PF_STAGE_XMB`. Прощупай текущие DMA transfers, повторный staging resident experts, fragmentation, coalescing и staging ring. Нужно понять сколько времени реально можно убрать с критического пути prefill, а не просто уменьшить количество копий.

**QEngine-B — GDN projection-conv + prefill preparation fusion.** `FLASH_DNCONVF`, строки5514–5550; `FLASH_DNF`, строки5383–5410. Объединение projection с convolution, устранение materialization промежуточных массивов и HBM round trips, fusion подготовки chunked recurrence. На T1 нет LoRA correction, поэтому этот путь должен быть проще, чем на T2. Сохраняй исходную арифметику, проверяй actual ISA, FMA contraction и порядок reductions.

**QEngine-C — Dynamic VRAM aliasing.** `FLASH_PFB_ALIAS`, `FLASH_PFB_BIG`, `FLASH_PF_STAGE_XMB`, `FLASH_SS_LEND`. Phase-adaptive physical backing, переиспользование страниц KV/PP workspace/expert cache там, где lifetime это позволяет. HIP VMM уже проверен на наших gfx906. В цели есть actual capability и pooled-storage/graph receipts. Не повторяй RECON с нуля. Текущий `src/core/vmm.cpp` на HIP ещё требует реализации. Не алиась live KV или in-flight speculative state, сохраняй reserves и графовые адреса.

### Донор 2 — ATOM Mono / FlyDSL

https://github.com/ROCm/ATOM/tree/6e752ba080f8b405b7a1ab3730e94090dcac9a48/atom/models/qwen38/mono

https://github.com/ROCm/FlyDSL/tree/547fbc2deb9e7274bf7a2408a64bff2dcc25bafe/kernels/monokernel

Изучи actual Flash-Next whole-block execution, persistent scheduling, task/stage layout, fine-grained dependencies и reuse intermediates. Не путай настоящий persistent execution с fusion двух соседних kernels. Переносим архитектурные принципы, не пытаемся исполнять gfx950/MFMA kernels на gfx906. Сначала проверяем существенный whole-block benefit, затем более крупный owner segment.

### Донор 3 — NInfer

https://github.com/Neroued/ninfer/tree/09d8227db516e56cea0be3d770ed98cd2a6ebf9d

Resident grouped expert execution, routing, miss metadata, speculative paths. Но не повторяй неудачный P17 decode протокол только потому что теперь T1. Сначала новый профиль, затем принципиально другая проверяемая гипотеза.

### Донор 4 — llama.cpp few-row MMQ

https://github.com/ggml-org/llama.cpp/pull/33584

Исследуй переиспользование весов между verification rows, weight decode, activation reuse и специализированные few-row kernels. Нужен native wave64 подход для наших UD типов, Q6_K/Q8, а не порт CUDA FP8 instructions или изменение precision.

Также используй уже собранные source reviews Gufo, PolyStrata, Seppia и vLLM. Не открывай все направления одновременно, выбирай по фактическому critical path.

## 5. Отрицательные результаты — не повторять

В предыдущем T2 раунде уже проверили:

- P17 GPU miss-only planner: функционально exact, но лучший V6 медленнее I15 на3,8%.
- Снижение consume grid80→16CTA ещё ухудшило результат.
- P16 локальные GDN core/q-only fusion: exact, но оценочный выигрыш полного окна всего0,08–0,16%.
- GU21 low-bit composition: меньше веса, но существенно больше output tokens и хуже AgentOps E2E.
- Generic serial W3 проиграл оптимизированному W2.
- Экспериментальная full residency не гарантировала лучший tests-pass.

Receipts лежат в `$A`. Сохраняй их как знания, не перепроверяй те же гипотезы под новыми именами. Но и не считай отрицательный результат одного компонента доказательством невозможности всей архитектуры.

## 6. Как работать

План это езда по GPS, а не по рельсам. План мнём как глину (глиномес). Используй текущий план как карту гипотез, а не жёсткий маршрут.

Приступай к P1, получи фактический T1 baseline. После переходи от RECON к реализации цели.

Работай автономно длинными циклами:

**Профилирование → гипотеза → временный прототип/бенчмарк → измерение → анализ → рефлексия → реализация → E2E → следующий эксперимент.**

Если воспроизводимо получен профит — квалифицируй, коммит и пуш в main, сборка production бинарника, далее это новый baseline для следующих правок.

Закрепляем результат и идём дальше.

При неудачах выясняй почему ожидания не подтвердились, пересматривай гипотезы и пробуй другие подходы. Не зацикливайся на одном направлении. После существенных изменений перепрофилируй бинарник, утечка может переместиться.

Не закрывай цель после трёх локальных экспериментов. Продолжай пока остаются перспективные проверяемые гипотезы в активном scope.

Трудоёмкость реализации сама по себе не причина отклонять сильную архитектурную гипотезу.

Используй сабагента @general для независимого ревью, максимум один одновременно. Проверяй выводы сабагента, actual source/ISA/receipts самостоятельно.

## 7. Квалификация и ограничения

Мы разгоняем inference, а не ухудшаем модель ради красивых цифр.

Сохраняем original UD 3.1 weights, HC194 BF16, INT8 KV, native MTP, context и нормальные VRAM reserves.

Не возвращаемся к GU21/IQ2/requant, KV ниже INT8, MXFP4 или Q4_0 TigerGlass.

T1 и T2 могут давать разные trajectories, между ними не требуется bitwise equality. Но exact оптимизации внутри одного T1 baseline должны проходить соответствующие parity gates.

Для AgentOps важны правильное решение задачи, время до tests-pass, reasoning/completion tokens, количество turns/tools/retries, PP/TG/TTFT, реальные тесты, а не только красивый output.

Не увеличивай бюджеты и не меняй golden tests ради прохождения кандидата.

Перед production qualification проверяй state, MTP commit/rollback, STOP/drain/reset/remount, prefix reuse, long-context256K, authenticated HTTP и фактическую identity бинарника.

Не используй T2 conversation snapshots как T1.

GPU эксперименты проводить через существующий exclusive lease и recovery, при неудаче штатно восстанавливать последний qualified production.

Не трогай частоты/вольтаж, системные настройки и резервы без отдельного согласования.

## 8. Живой документ цели

Делай копию этой подсказки в существующую цель: `docs/goals/2026-12-03-ud-loopfast-t2.md`.

Помни что документ с целью это глина, её можно мять как угодно по ходу работ. В эту глину пиши успехи, неудачи, причины, actual measurements, коммиты, выбранный baseline, актуальный следующий эксперимент.

Обновляй живое состояние в начале документа, чтобы там не висел старый production после новых итераций. Сохраняй предыдущий T2 R&D как исторический журнал.

В финале покажи:

- Фактический начальный T1 baseline.
- Текущий достигнутый PP/TG по контекстам.
- AgentOps E2E относительно I15 T2.
- Какие оптимизации дали профит.
- Какие гипотезы не подтвердились и почему.
- Оставшиеся ограничения.
- Qualified production commit/ELF и rollback.
- Воспроизводимые исходники, бенчмарки и raw receipts.

**Приступай к работе. Сначала получить реальный stock T1 на текущем UD 3.1, сделать замеры prefill/decode, затем итеративно разгонять этот путь. Не заканчивай на составлении очередного плана.**

## T1-0 — first full-target I15 stock baseline (2026-12-05)

Original runtime ef72eed8 / ELF de30a73de65a63ce95aed598be750fa5615fc843cd36937e3f8d083eb8494e1a, native UD3.1/HC194/MTP W2, INT8 resident32768/configured393216, split10/23/36, PP4096, pw0, static inherited T2 profile, reserves1600/2300. No adapter/LOOP_LAB/T2 memory flags. Common I15 kernels remain enabled. The ordinary route unexpectedly defaults to tail7 because STRATA_HIP_GFX906 compat compilation is not STRATA_USE_HIP; initial v1 was intentionally cancelled and safely restored. Correct v2 explicitly uses STRATA_ROUTE_TAIL_SKIP=0 and --suffix-draft0. No weights/precision/system clocks changed.

- cold-4096: PP377.022tok/s, PP10.8641s, TTFT10.9891s, reuse0, output1.
- cold-16384: PP821.270tok/s, PP19.9496s, TTFT20.0503s, reuse0, output1.
- cold-65536: PP1142.481tok/s, PP57.3629s, TTFT57.4273s, reuse0, output25.
- cold-131072: PP1201.071tok/s, PP109.1293s, TTFT109.2105s, reuse0, output25.
- cold-262144: PP1194.828tok/s, PP219.3989s, TTFT219.5317s, reuse0, output25.

- coding-C04-512: native TG37.2228tok/s; actual first-ID→DONE37.2355tok/s; 512tokens, MTP242/270, TTFT1783.277ms.
- coding-C01-256: native TG40.1285tok/s; actual first-ID→DONE40.1668tok/s; 256tokens, MTP118/138, TTFT1653.601ms.

Ordinary DONE TG starts before its first verify window. The frozen v2 convenience field named tg_postfirst_tps used (n−1)/nativeTG; root analysis corrects the interpretation without changing receipts: native n/TG and independently reconstructed (n−1)/(first-ID→DONE). Never mix these with LOOP timer semantics or promote the one-token EOS rows as decode speed. Long semantic answers are25tokens, not sustained reasoning.

Cached10K append TTFTms: 32→758.690, 97→1290.259, 141→1653.679, 405→2618.563, 512→2957.460, 4096→11154.509. All exact expected prefix lengths and JSON answers. STOP stopped at17tokens; next cold C04 reproduces first256 of initial512. The remount-tag request actually has reuse0: ckpt0 consumed the only live retained prefix; it is a cold semantic check. Dedicated ckpt1 park/remount and equality gates are still required.

Physical cache slots4271/4097/4172/3626=16166 (35,047MiB reported expert cache). Boundary-only sysfs minimum free MiB 3292.38,2963.84,2965.05,2832.05; no transient-peak claim. Full393216 and sustained256K not measured. Same old placement is temporary; fresh stock routing profile next.

Artifacts A/t1-stock-i15-baseline-v2{-raw,-receipts.tar.gz,-root-analysis.json}; archive SHA bbef1da3ed087277920f424bb15390e43cc30c5d86bba49b1a88024f06511091. Root independent analyzer A/analyze_t1_baseline_v2.py validates all35 raw replies, actual identity/config,10 JSON semantics, slots and STOP recovery. Root analysis SHA 2b374a9ee8d401b50d568b833df879a9edbf19c7845478a692b93440ac7a3493. v2 job0/lease0 and actual authenticated I15 restoration passed. This is measured T1, not qualified production; actual AgentOps and state gates pending.



## T1-1 — ordinary T1 profile and CPU role-view transplant (2026-12-05)

Profile packet A/t1-stock-i15-profile-v1; archive de09c80ee831b5305d18a54bcb279da10e1b20f5089d3c1b9efa46f5aad0636a. Root replay A/t1-stock-i15-profile-v1-root-analysis.json. Five requests exact relative to baseline v2 (tokens, MTP accepted/offered, cache hits/lookups, reuse/read); the timing observer is not a headline speed run. C04cap512:271 windows,1.89 tokens/window,52.31ms/window, verify50.13; jobs17.10ms/window, CPU execution6.73ms/window. Stage inclusive profiles8.54/14.30/13.37/12.83ms include CPU waits; they MUST NOT be added to CPU host timers or interpreted as entirely removable wait. Append405:93.20ms/window, jobs51.22, CPU13.05. Prefill host staging is accumulated worker time, not the critical path. PP4096 stages show broad expert/HC/GDN/QSA compute; wait-copy mostly0.3–3%, so transfer byte reduction alone is insufficient proof of E2E gain. Routing trace 4d9dd0eefa9e146c5326d8012bc9e2155921287d700c2ff0e220ffd058230ca1 contains27024 records,563 verification rows per layer,10 experts/row; includes rejected draft rows, unit-frequency counts only.

Root source audit: I1 immutable role views were enabled only inside LOOP. Ordinary four-owner verifier shares a single Drive; common expert dispatcher already supports exact native role views <=4 rows with format/range fallbacks. T1 setter selects this existing mechanism, no second kernels. v2 source729049b0/patch4a9bba48; ELF464c82241071c9a0567fbc320b625f3bf2a8d6ec760f887332435c3bdfd1876c. Build receipt f755456ad797256fb50f11a13370d63585f3e181fa38010fc4f5d4410bf809b1, kernels bf34a0f36570e76b3cebed86cfeffc45571f8e8e6e781724ffa52759b26fe0a1; engine/prefill/spec libraries also byte-identical I15. Strict defaultOFF guards restrict initial qualification to static original native mmap, four owners10/23/36,W2/pw0,tail0,lookup0,no PCIe/offload/Foresight. Per-request PCIe override rejected before state mutation. ABBA outcome to follow.


### T1-1 ABBA — reproducible host dispatch gain

Packet A/t1-roleview-i15-abba-v1, raw archive b4c5331585f06287518c8df96c37201fc28481be993c43f60ed5f3db87e52ac9, independent root replay t1-roleview-i15-abba-v1-root-analysis.json PASS. Five fresh processes I15 / same ELF OFF / ON / ON / OFF;20 requests exact in tokens/text/finish/reuse/read/MTP/cache/chunk/streamed counts. C04cap512 OFF13618.3/13614.9ms, ON9106.2/9079.3ms; mean TG37.60→56.31tok/s (+49.75%), duration−33.22%. C01cap256 OFF6281.4/6290.2ms, ON4540.2/4530.6ms;40.73→56.44 (+38.59%), duration−27.85%. Candidate ranges do not overlap control ranges; two repeats are not a confidence interval. C04 CPU role job counters0/0/10656/7387/858, contiguous blob_bytes0 vs24,904,755,200OFF, jobs0.03ms/window vs16.98. CPU execute ~6.6ms/window unchanged; same math, data no longer copied into contiguous staging. Native file_read_MB includes direct role ranges and is not physical disk or HBM traffic; do not compare that field as assembly bytes. GPU profile not enabled in ABBA. Both job/lease0, restored actual I15 T2 ELF/auth/idle PASS. Not yet production qualified: full state/HTTP remain pending.


### T1-1 — root state qualification replay / v3 (2026-12-05)

- Source v3 generate.cpp SHA256 abf5cd33484e33ab962de67eba1e85bcde7aafada7adf2fa28d98c64befdd2f8; ELF5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378. v2→v3 delta только внутри diagnostic state_hash guard; default HTTP без observers. Все четыре static libraries byte-identical I15. Default role-view OFF, qualified strict admission pw0/spec2/max-t2.
- Frozen t1-roleview-i15-state-v1, run mtp-serve-run-20261205-201000: job0/lease0, I15T2 штатно restored, actual identity/auth passed. Archive22,085,247B/86files SHA256 e8ebdb4f6384117efc41548feefa5322792c4b37102896f1989a8eab566ea1a3. Root analyzer A/analyze_t1_roleview_state_v1.py / t1-roleview-i15-state-v1-root-analysis.json independently replays raw wire/logs and binary logits, validates devices0/1/2/3, ranges0:10/10:23/23:36/36:48, QSA2/3/4/3 and GDN8/10/9/9.
- C0/N1 same-ELF13requests each:26total,11 noncancelled each×4owners=88 fingerprints,12 first logits each=24dumps,248320F32 values/dump. Tokens/text/finish/MTP/cache/chunk/streamed/offloaded exact; accepted and rejected MTP windows covered. Inactive stale tails retained separately; in this run even they matched across arms.
- STOP decode after16 yields17cancelled tokens; STOP prefill interrupts64K fixture afterpartialread; follow-up cold C04/C01 reproduce original tokens, full active owner state and first logits. Snapshot remount reuses10233/10240tokens, reads7, four readback=ok owners with draft ownership onlylastcard; native MTP ring verify mode2/sourceRAM. Long262144 cold originalsemanticanswer25tokens exact. No sustainedlongTG claim.
- Observer scope: session residual hash is ss.R prefill/scratch, not verifier final_R. Legacy MTP hash [0,min(L,max_cells)) can include inactive cells, so do not equate it with precise committed frontier; snapshot readback, rollback coverage and exact follow-up provide functional checks. Full hashing extends wire DONE wall; diagnostic wire TG is not inference performance. Native long PP C0/N1 about1196tok/s, no PP speedup claim.
- Next active packet t1-roleview-i15-agentops-v1 input8cea4305f94fcead39cbf875c71e6abd1fe9b874977d20b008d997a140048a2e: frozen actual parser-hold/tokenizer-spans/runconfig-atomic,12turns4096tokens900s unchanged, same v3 ELF OFF/ON via authenticated HTTP. T1 production is still pending. Prepared scripts do not constitute qualified deployment.
- PW2 source review: role views already support shared immutable Drive under synchronous callbacks; width6 known reads safely fall back to blobs because max_view_rows4. Future candidate must distinguish verifiercapacity6 from MTPwidth2. Extra PW2 allocation changes cache sizing; isolate scheduler with same-placement debug switch. Current IQ_MT_MIN default2 can change grouping arithmetic; do not silently set1 and label exact. Existing first-logits observer is serial-only, and raw speculative MTP scratch is not a precise cross-scheduler state oracle. No PW2 experiment run yet.


### T1-1 — authenticated AgentOps exact replay and heldout freeze (2026-12-05)

Frozen packet t1-roleview-i15-agentops-v1 input8cea4305f94fcead39cbf875c71e6abd1fe9b874977d20b008d997a140048a2e, run mtp-serve-run-20261205-202347. Raw archive4,753,430B/964files SHA256f014570880d3a35d79f0887f71132cf7ac94d8755242e88d402302c1d4c7bad2. Actual native v3 ELF5c0f8ce6, original server/frontend, authenticated401 gate, stock4owners, unchanged config and golden tests/budgets, natural QUIT0 on both arms. Root independent A/analyze_t1_roleview_agentops_v1.py validates full test inventory, unmodified tests, actual source fixes, exact trajectories/usage and native DONE/MTP/cache fields.

- C0/OFF: parser-hold251.159985s; tokenizer-spans152.454727s; runconfig-atomic184.987608s. Total588.602320s,15726completiontokens,31turns41tools2recoverable tool-argument errors.
- N1/ON: parser-hold201.500686s; tokenizer-spans122.448178s; runconfig-atomic142.268530s. Total466.217394s, same15726tokens31turns41tools2errors; all source fixes and tool trajectories exact. Tests-pass wall−20.79246%. One OFF/ON sequence is descriptive E2E timing, not a confidence interval.
- Native32requests including warmup: aggregate TG37.75931→53.00555tok/s,15727nativeoutputtokens, MTP7066/8647 unchanged, maximum actual prompt25511. NativePP total178941.6→177148.6ms; no prefill optimization claim. Usage does not split reasoning tokens, so none invented.
- Historical I15 T2 N1 same frozen task budgets:333.919594s,9034tokens,21turns22tools0errors. Current optimized T1 is39.61966% slower in historical aggregate E2E due to a different trajectory; this is not a same-day causal comparison. Higher T1 TG alone is not model productivity.
- Frozen driver has a reporting assertion that equates tests-pass with tests-pass AND zero argument errors. Both models really pass3/3 tests but both have2 corrected read_file max_lines errors; final assert therefore yields job1/lease1. Raw failure is preserved, stricter zero-error filter stays FAIL. Root report ROOT_T1_AGENTOPS_TESTS_AND_EXACT_REPLAY_PASS separates correctness/exactness from tool efficiency; no tests, outputs or budgets changed. Lease successfully restored actual/authenticated I15 T2. This observation is not yet a production selection.
- New heldout tasks save-retry-liveness (13tests) and logit-bias-cache-identity (12tests), both actual current serving modules with injected regressions. All81 reference files match ef72 git objects and golden tests unchanged. Frozen manifestd771b526d7eb67f728d4ac5abe813973aa184d65133c216f85e831b16f8cb2a5, bundle7de7c9b693690c51f503da80a41b544da23c59103b101f55d1575163b7a185ae. Actual isolated CPU qualification13+12 referencePASS/mutantFAIL, runSHA6734bf4e82fcacbe073d3963f9fd48dff530ee1fe2002087f67f54c328053fb8. Same original12turn4096token900s limits and CPUimage; model gate not yet run.


### T1-1 — heldout golden PASS, semantic source review FAIL (2026-12-05)

Actual frozen t1-roleview-i15-heldout-v1 run mtp-serve-run-20261205-205756; input396b513888a7fa87197ec988634be7ec7a40c2b0716cb7d373e08a30b68c1a4c, manifest04fee3ac6459040a44619bcb43fb23c0b72a587ccf3226d2a51a1dea0439b7cf. Raw archive1,644,784B/379files SHAe67d013070901138fb1c508e4c459d56c2ce1394cf467bb76e5ef91b094066ee; job0/lease0, naturalQUIT0, actualauthI15restore. FreshN1/v3only; no matched speedup claim. Root independently replayed test receipts, original25tests/inventory, unchangedbudgets, actualELF, outputs/sources and nativeDONE.

- save-retry-liveness:159.608318s,12turns17tools3edits5429completiontokens,0argerrors,13/13tests. Actual outputbd22a8cd restores engine/process identity+ended+liveness checks whilewaiting/beforeretry; root semantic reviewPASS.
- logit-bias-cache-identity:119.987746s,9turns10tools3edits4311tokens,0argerrors,12/12goldentests. Actual output0861c8468a338dfb0845fe608d4ec928d43744406a0fe0bd8e41cc527754c63e incorrectly omits dict-vs-pair-list form from key. After valid64-pair false warmup, invaliddictfalse returns64bans instead ofValueError. Nestedlisttoken/bias atlength64 raisesTypeError at_cache.get instead ofuncached/referenceValueError. This violates the original frozen task text; goldentests lacked these edges. Do not repair output by hand or altergoldens/budgets to claim model success. Main serving logit_bias source was never replaced with the model's task output.
- Both root and independentgeneral reproduced the violations. Independentprobe A/t1-heldout-logit-independent-review-v1.py/resultSHA b8e83acf285860db2c9e3c241842425ee8e44b3d922998870cc0006b2ab5ee62. Root source reviewSHA75647403f4ead1698d4edfe8334372af816d177382ee9660f121f1a5a58aa3fe. Root report t1-roleview-i15-heldout-v1-root-analysis.json retains ROOT_T1_HELDOUT_TESTS_PASS but full_task_correctness_qualified=false. No runtime regression is established by thissingleN1task: priorOFF/ONexactness remainsvalid. Fullheldoutquality blocksT1productionproof, not further authorized performanceR&D.
- Totalgoldentests-pass279.596064s,9740completiontokens21turns27tools0errors; native23segments9724tokens, TG52.72178aggregate, PP95.2442s. APIusage includes insertedwraptokens and one emittednativeovershoot; no fabricatedreasoningbreakdown.
- HTTPexistinganswer-room budget3072/max4096 causednative seq16cancel3073 followedbyseq17 continuation. STRATA_HTTP_BUDGET_NATURAL_DONE is guarded by --loop-adapter and inertstockT1. Actualcontinuationprompt8338,reuse8320(5248+3072),read18,PP285ms,TG1418.6ms. OrdinarySTOP alreadyretains consumedprefix; do not claim3072-token reread or removableinitial6.84sPP. BothnativePP+TG sum65.5271s vsHTTP65.546409s, no doublecount. NaturalDONEtransplant needs tangiblebenefit beforeimplementation.

### T1-2 — PW2 actual dispatch at fixed allocation; default2 nonexact (2026-12-05)

Narrowv4hostadmission source5ae295aa2fbb0ed20b69971da9d97aca49dea8df5c48d7d392b3a689afb19934, ELF404b3d414bf4e18f9c48c631ced8c4703b706641cb1c7fa834a728ab3fe819fb, all4staticlibrariesI15identical. Allows qualifiedserialpw0/spec2 or existingpw2/spec6 withmaxT2,lastcarddraft,captureenabled,noheadalias. Maxroleviewrows4 and fallback unchanged; spec6 is capacity, not6drafts. Not integrated intoG runtimeyet.

Packet t1-pw2-sameplacement-v1 input5dad64a4ea22e08232690708c8a6a24c53b5636d2fc40d0e53e1266b7eccaf6b; manifestbbe60e47c59b809bb51d0f90b069011cc7de44c377c99777f5b28295ce47b97e; run210610, job0lease0actualI15restore. Rawarchive469de42e061821ace0732a826308a995220a24e6b09bc1ba77727fb44b27d040. OneprocessCLIwp2/spec6/max2, debugrequestswitch0/2, staticplacement/reserves unchangedwithinrun, KNOWN_PP4off, PENALTY_PW2on, IQ_MT_MINabsent/default2. Two warmups then8ABBArequests, no measuredlazycaptures. Physicalslots4271/4026/4098/3549=15944,34561MiBcache (222slots/486MiBless thanserial-onlyallocation); do not conflate acrossplacement.

C04cap512 serial9204.5/9027.8ms(mean56.164TG), PW26138.6/5975.5ms(mean84.530TG). C01cap256 serial4677.9/4609.6ms(mean55.128TG), PW23111.9/3032.4ms(mean83.329TG). Same-mode repeats exact; crossmode362/46 differingtokenpositions, so −33.56%/−33.84% durations are descriptive, confoundedbydifferenttrajectories. ActualC04pipeline277windows,259speculative,210onpath49rollback17belowgate; C01 140windows127spec101onpath26rollback12belowgate. Effectivewindow21.57–22.23ms vsserial~33–34ms. No fullstate/quality qualification orpromotion.

Source native_expert.cpp136–145/274 explicitly documents default2 group-size-dependent CPU rounding; generate.cpp16549 promises bitwise scheduler independence withIQ_MT_MIN1. Next explicitIQ1botharms matchedcontrol, not a silentbaselinechange orprecisionreduction. Preservedefault2resultasreceipt. Continue measuredPP2→PP4/profile/batch tuning; donotdeclaretargetclosed.

### T1-2 — PW2 IQ1: same-placement exact measured gain (2026-12-05)

Frozen packet `t1-pw2-iq1-v1`, input c0705e5efa51f1f35bd2f7aac0420c594cf80cbe8cac7a30c8e44454bdd6aec2,
manifest 237a8011b928b732829f5bc81202ed834197a68fcb17b852f4a3ffe5787b47a0.
Run mtp-serve-run-20261205-211309; job0/lease0, actual authenticated I15 restore.
Raw archive 5d04b86f1031e53e99497ce1fc840a360f127ef6c4114d5468a42aa0bda84dd6,
76,305 B / 52 files. Root `analyze_t1_pw2.py` independently replayed protocol,
actual ELF/env/args, same placement, dispatch and no measured lazy captures.

Same v4 ELF404b3d41, CLI PW2/spec6/maxT2, role views ON, knownPP4 OFF,
penaltyPW2 ON, IQ_MT_MIN=1 explicitly in BOTH request-switch PW0/PW2 arms.
This changes the original default2 single-row CPU reduction path; original
UD/HC194 types, INT8 KV, W2 drafts, context and reserves are unchanged.
No bitwise claim to the old default2 baseline.

- C04 cap512 ABBA native TG ms: 9117.7 / 6022.2 / 5964.6 / 9079.4.
  Serial mean 56.27270 tok/s; PW2 85.42730 tok/s, duration −34.12797%.
- C01 cap256: 4510.7 / 3062.1 / 3036.2 / 4495.4 ms.
  Serial 56.85036 tok/s; PW2 83.95782 tok/s, duration −32.28701%.
- All measured output tokens exact across modes and repeats. Two repeats are
  a matched screen, not a confidence interval. Actual pipeline counters verify
  dispatch; spec6 is verifier capacity, not six MTP drafts.
- Same slots4271/4026/4098/3549, cache34561 MiB. Boundary minimum free
  3236.914/3063.289/3069.621/2997.453 MiB, not peak allocator measurements.
- Full authoritative state/rollback/remount and frozen AgentOps qualification
  remain open. Serial-only first-logits observer and raw speculative MTP tails
  cannot be treated as valid cross-PW authoritative-state oracles.

### T1-1 — matched heldout C0 establishes nonregression, not full task PASS (2026-12-05)

`t1-roleview-i15-heldout-c0-v1` input e1720d592b2dfd6fe524e63c1147ac5fda094d7b35562258e7b42fff2d67b4a1,
manifest 5f3e19afed9243f59f4b6b8648680ff51723a3f2cf653170d526df0922f554a1.
Run mtp-serve-run-20261205-211833, job0/lease0, naturalQUIT and I15 actual
identity/authenticated smoke restored. Raw archive
5c622c7f648dcad1fbb519ce1e8bc3639e7970aa2c1064d42cee5727f8802c33,
1,652,641 B / 383 files.

Only role-view flag is OFF; same v3 ELF, assets, placement, frozen tasks,
budgets, sampler and golden tests. Both complete trajectory files and final
source bytes match N1 exactly. Native23 segment semantics/MTP/cache/chunks
also match; timings and counted source-range traffic are not parity fields.

- SAVE: C0 192.565726 s vs N1 159.608318 s; correct source repair in both.
- Logit bias: C0 139.575764 s vs N1 119.987746 s; the SAME incomplete source
  repair in both. Missing dict/pairlist distinction and unhashable validation
  remain failures of the original requested task despite unchanged12/12 tests.
- Total tests-pass 332.141490→279.596064 s (−15.82019%), same9740 completion
  tokens / 21 turns / 27 tools / zero argument errors. One fresh process per
  arm, N1 then C0; descriptive task timing, no statistical interval.
- Native aggregate decode41.08046→52.72178 tok/s. No T2 heldout comparison;
  quality parity with T2 is not established. Original3 tasks separately show
  role-view T1 tests-pass466.217 s vs historical I15T2 333.920 s with different
  trajectories/token counts. Never substitute native tok/s for this E2E result.

Root replay `analyze_t1_heldout_matched_v1.py` records
ROOT_T1_ROLEVIEW_HELDOUT_EXACT_NONREGRESSION_WITH_INHERITED_TASK_FAILURE.
No model output, golden test, budget or old negative proof was changed.
Current strict full-task production proof remains blocked; continue PW2 and
prefill qualification within the authorized T1 scope.

### T1-3 — existing borrowing before larger owned PP buffers (2026-12-05)

Independent review `t1-prefill-borrow-source-review-v1.json`, SHA
f97c49fa971332c4fb4da12c6b98f5c8af803bd9e63ca8b762c7e95c56a59bf3,
and root source readback found ordinary per-owner variable-size native cache
loans, complete prefill-chain drain, same-slot refill and residency publication
before verifier/decode. Immutable GGUF role views never point into GPU loans.
Default borrowing can increase startup cache and change numerical placement;
do not call it same-placement exact optimization. It does not borrow live KV.

Owned PP8192 adds2720 MiB/owner to admission heuristic versus4096. First
test existing PP4096 borrowing at unchanged1600/2300 reserves and pipe0.
Packet `t1-prefill-borrow-diag-v1`: input
96f5c6f57de7e4ab3a6414ec83656780dbc0efd13f455923d34ff5831d5d4517,
manifest696a75b1077df4e29f188281b947f6acf2f2d306c1a7e677c52416a001581025.
It exercises STOP/reset/append/remount and64K semantic lookup, with all-owner
hashes/first logits/residency readback/trace. Observer timing is not clean
performance. Actual startup: owner0 keeps owned prompt buffers; owners1–3
borrow1046/1084/1080 slots from5490/5614/5062. Final measurements pending.

Refill cost already belongs to native PP/TTFT; never add it again. The decode
file_blob_bytes counter starts after refill and cannot prove refill assembly
was avoided. Keep default STRATA_REFILL_PARTS policy for the first screen.
Natural-DONE transplant is parked: actual ordinary STOP preserved8320 tokens
and continuation read18 wrap tokens. There was no3072-token reread to remove.

### T1-3 — borrower diagnostic, scoped raw-MTP failure and refill cost (2026-12-05)

Run mtp-serve-run-20261205-213021,15requests; raw archive
c25a52f7a0634761a119d951954feee75d1a65018cbc2ef2de9b68845ef6b164,
12,852,931B/65files. Frozen observer job1/lease1 asserts whole state after64K
then fresh C04. Native all requests/QUIT completed; actual I15 restored.
Root replay preserves the FAIL and localizes the sole differing field to owner3
raw MTP hash atL496:2b6e97c0e5dc0e38→de5e2cf31c059f0b. Main GDN/PLE/QSA
KV/indexer/tails/dead/pooled_full/block_pos of all4owners, scratch and first
logits match. Output IDs and accepted/offered match in these reset requests.
Actual residency checks at256/512windows report0mismatches and0stale activation.
All4 RAM snapshot readbacks passed; remount reused10233/read7.

Slots4271/5490/5614/5062=20437. Boundary minimum free
3293.398/2177.645/2180.875/2045.914MiB; not peak measurements. Actual borrow
topology: owner0 owned, other3 loan1046/1084/1080slots. Refill1153slots takes
~864.9ms of2537.7ms small PP;3210slots2414.1ms of22322.6ms cold16K and
2460.9ms of59705.3ms cold64K. Diagnostic timings include observers; refill
already belongs to PP/TTFT and includes required transfer work.

Cold reset zeroes main sessions but not separate MTP; final cap/EOS skips
catch-up. Raw MTP[0,L) therefore is not a canonical committed prefix. Its
bytes may affect later proposals; do not rename them universally inactive.
Versioned functional continuation/acceptance is required, not silent removal
of a failing assertion. Source review71bf8022 and root
t1-prefill-borrow-diag-v1-root-analysis.json preserve this distinction.

Existing REFILL_PARTS is source-admitted on immutable gate/up/down spans and
same variable-size device slots;3copies replace one assembled blob copy.
No guaranteed speedup: pageable HIP registration/staging may offset savings.
Leave REFILL_BLOCKING and REFILL_SERIAL ABSENT (even '=0' enables them).
Review d3b73a7ef0e8f33a0581f81ca20c2e69ba8a79fdddf3b6f6b249704dd0e08adf.

### T1-2 — PW2 IQ1 heldout quality failure and new HTTP critical path (2026-12-05)

Input c09c9e76cf6dc4393a9a430c525a449366261f57fa7db8011445f8e6e9d9a8eb,
manifest016d44adda8d72ad561aa106b102a87fb3757447417e9f5a6f924ce923dd0700;
run213844, raw archive8c40b9ad30489774e2b9b180b9a9e2274cce0390821ef02471c6ff0d4d390e49,
1,578,102B/367files. Job1/lease1 reflect model tests FAIL; owned native QUIT0,
actual selected I15/auth restore passed. Original fixtures/goldens/budgets,
server/frontend, sampler, UD/HC194/INT8/reserves unchanged. Explicit IQ1/PW2,
v4 ELF404b3d41, decode timing counters; this is diagnostic task timing.

- SAVE:112.449781s until turn_limit,12turns17tools1argument error,4288completion
  tokens. Only run_tests was turn10 on mutant; turns11–12 renamed helper but
  left same_process() undefined before retry. Root and independent probes
  reproduce NameError after1call versus reference success after2. Actual final
  aee146a6190fce5e613983683417d7027d2dfd6cadf2d3d44728831f40d3dd91.
- Logit:12/12tests-pass116.665619s,6turns8tools0errors,5628tokens. Final
  b85b6e75eabc8cec5edb670765be384b539c68a9af10e358d83969af46f7215c restores
  JSON identity and value/error semantics on tested forms. sort_keys=True
  disables caching for accepted Python dict with mixed int/str keys:2normalizer
  calls/cache0 vsreference1/cache1 on two equal objects. Ordinary HTTP JSON
  object/string keys and pair lists retain cache hits. Do not claim full cache
  coverage equivalence; the prior false-dict/unhashable semantic bug is absent.
- Total9916completion tokens18turns25tools1error; no total tests-pass value.
  Native20segments9901output tokens, TG135030.5ms/73.32417tok/s, PP96587.6ms,
  MTP4276/5608, maxprompt13812. Actual speculative/on-path/rollback counters
  recorded. No production qualification; no token count invented as reasoning.

New critical-path evidence: native seq16 emitted3074 before HTTP reasoning
budget3072 STOP. Continuation seq17 prompt8338/reuse5243/read3095, PP9085.1ms,
TG1901.9ms. Serial prior N1 reused8320/read18 withPP285ms. Actual HTTP turn
60.349157s vs two native PP+TG60.3323s (16.857ms residual); no double counting.
This is a materially different PW2 STOP-frontier condition, so reopen a narrow
stock-PW2 natural-DONE/cap experiment. Expected live8319/read19 is a source
hypothesis, not a measured benefit. Keep the serial negative result intact.

Root analyzer t1-pw2-iq1-heldout-v1-root-analysis.json reports
ROOT_T1_PW2_HELDOUT_TESTS_FAIL. Independent semantic review
cee786d534e4ee1339eb89c30b3fac2495e3ec9c2caa9392c6bb20418f20928e;
root repeated bounded probes. Probe-created Python bytecode in NC analysis
copies was removed and all367archive files reverified; no model source/golden
or remote raw result changed. Subsequent probes disable bytecode writes.

Functional state packet t1-pw2-iq1-state-v1 input
81ab8a7f10f1293ee7650adad6f55fae57eac46b4c6f58e394d866acc54da8f5,
manifest a0ec95a85f9992d491b36c04b958bc98306db22989bf406b75ad2d93aa9f3009
is currently running:19requests per PW0/PW2 with identical allocations/IQ1,
actual forced wrong-guess witness before terminal cleanup, aligned committed
main-state comparisons, STOP/reset/live continuation/64K/remount/256K.
No first-logits or raw canonical-MTP parity claim. Observer timings not speed.

### T1-1 — PW2 state V1 frozen failure: checkpoint/prefill program confound

Run `mtp-serve-run-20261205-214619`: job1/lease1, actual I15 restore PASS.
Raw archive `2ea1666f239d680eb4883a4edb3988cceed7dbadcdd79a68d122579a026d2930`, 94,056 bytes/54 files. All19 PW0 requests completed including 256K; PW2 never started. Initial C04ckpt1 and resetckpt0 had identical256 target IDs/120accepted136offered but different actual prefill programs [234,240] vs[240]. Active GDN/KV/PLE/indexer bytes differ; this is not inert metadata and no fields were discarded. Source uses turn cuts/known verifier rows for checkpoint-enabled6tokenheader; ckpt0 turns cuts off. InitialC04ckpt1 vsfresh-after64Kckpt1 and both live continuations are fully exact in all raw owner/state fields. C01ckpt0 vsresetafterPPstop mainstate exact; rawowner3MTPdiff retained.

V2 freezes identicalruntime19request×2 schedule, changing only three C04reset/force checkpoint choices toTrue and recording/asserting actualPPtokenpartitions beforestatecomparison. Input `15b3f3ae9223f934a78b5e42387eabf0c1d2ac5cd5dd279b98197cd3455c3bbb`, manifest `bc32c2ff5a3e9ac64aa1aa9e88739e38fb897ca612a44c31ed176eb1557f2ebf`. This is a new hardware gate, not a relabel ofV1. FullPW2state and taskquality remain unqualified.

V2 source review blocked beforeGPU: forcedckpt1 сохраняетcheckpoint234, поэтому immediate sameprompt reset имеетresume234, не0. V3 добавляет один C01cap1ckpt0detour (prompt185<checkpoint234, live496<parkmin4096), затем утверждаетcoldresume0. Twentyrequests×2, active-stateoracleunchanged. Inpute5a757da65c35e569993407d0a3b74d8d4868caa0ea334336e103dbd1ef65b83,manifestb9ce68b81b0cf4076fa120cbaab922585a2f85563ee273c279bdd31238735f97.

### T1-1 — published exact-transplant checkpoint and next bounded experiments

`396b1fba59085b85a1b5871e4ee0a63a53e4f36d` committed/pushed `origin main` fast-forward from9ea8f0f8. DefaultOFF role-view v3 sourceSHAabf5cd33, actual measured ELF5c0f8ce6; 87files include curated raw archives/analyses/replay/pins and entire normalized user prompt. KitMANIFEST3503bf011c6ee61762437f8843713d02cc2c76d0362db10d472bfc46f7670278. This is a qualified exact implementation transplant with bounded nonregression evidence, not a fully qualified T1 production selection. Originalstock semantic task limitation and PW2IQ1 SAVE failure remain.

StateV3 run220345: sameELF404b, explicitIQ1, 20requests×2. PW0 arm completed/evidencePASS; PW2running. No timing headline from state observers.

HTTP budget prototype `A/t1-http-budget-server-v1/server.py`, SHAa6b5f0d452b2c80a5e0f0f4897cdc9adc2422065084e7b8a150e259c24ed9f9b, newdefaultOFF`STRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE=1` plusoldflag1, currentexactPW2shape/env/nativeINFO and greedy/checkpoint-enabledrequest admission. LegacyLOOPbranch, parser/wrap/budgets/nativegenerate unchanged. Host29/29pass (18legacy+11stockprotocol/admissiontests with subcases). Initialhostfixture omittedruntime-addedROLEflag; fail retained separately, correctedfixture usesactualrecordedruntimeenv. NoGPUHTTPscreen or production change yet. Classification numerical retainedstate/scheduling, not universalstateparity.

Nextcapacityscreen `A/t1-pp-owned-capacity-v1`: samev3ELF5c0, roleON, serialW2/defaultIQ2, fixedreserves, ownedPP4096vs8192 only. Two warmups, cold16K/semantic64K/C04cap512/prime+append405. ActualINFO8192required, placement/VRAMledger/counters measured. Input67a559017f787559f48bbad5bb5c3977e8ac9135589824ed2449dc30689b9f81, manifeste5257b81c5844bf457c06bbdc1de6c2af893966bf8f9f1873c8f3dbf493abc4a. Newcapacity/placement numericalpolicy; no exact-arithmetic or taskquality claim beforehardware.


### T1 checkpoint — fixed owned PP capacity screen and localized PW2 state (2026-12-05)

- Source/runtime checkpoint main396b1fba59085b85a1b5871e4ee0a63a53e4f36d pushed; v3 ELF5c0f8ce652d2baf5480241761a8705c63a8a12794f5c7720d99f78d6d4a18378 remains an R&D artifact, not selected production.
- `t1-pw2-iq1-state-v3`: inpute5a757da65c35e569993407d0a3b74d8d4868caa0ea334336e103dbd1ef65b83, rawd597f083de50a3e0eabff221fb859915b0a468b24febc7dc8d8b11e8c9023a09 (74 files). Both20-request branches complete; frozen/root strict FAIL retained. Root `analyze_t1_pw2_state_v3.py` verifies all wire/identity/archive, rollback, STOP/reset, snapshots,256K and same-policy state. Cross-PW discrepancies limited to block_pos+pooled_full in ragged-C04-cap2/snapshot-detour (owners0–2) and append405/remount (owners0–1). Raw MTP/stale retained separately. Diagnostic timings are not clean throughput.
- `t1-pp-owned-capacity-v1` frozen but blocked before GPU by missing source-receipt/pins. `v2` adds those exact files, same runtime/driver/lease/wire; input1da6bae7003b0e19ae0b2661df431d76a08b99d7d6f79ac0fcb6d6b4b06e2d21, manifestc4ea2c26aa19e4e759623793939b83a3c6d64c6bc5921c66fa4822bce8b1a944. Run222032 job0/lease0, raw13aa8a20d6383280008b4904cef741f7e3046560d4a08834c4b6ccb877ed97a7 (70 files). Root `analyze_t1_pp_owned_capacity.py` independently verifies14 requests/all archive bytes, wire DONE/PP/IDs, same env/CLI except capacity and owned output paths, actual admission/identity/recovery.
- PP4096→8192 owned: slots[4271,4097,4172,3626]→[3633,2867,2912,2378], cache35047→25550MiB. PP16K19974.0→26459.3ms (+32.47%), PP64K57374.8→61871.2ms (+7.84%), cached append4052807.1→3449.8ms (+22.90%). Semantic64K/append JSON correct, prefix9835/read405 both. C04cap512 TG9067.5→11429.0ms; tokens diverge index263, so not an exact same-work speedup comparison. Extra CPU miss demand with reduced cache and different PP geometry; role-view counters blob_bytes0 both. 16K EOS1/64K25 tokens do not qualify sustained long decode. Boundary VRAM only, no high-water/HBM claim. Decision: retain owned4096, do not repeat unchanged8192.
- HTTP screen `t1-pw2-http-budget-screen-v1` inputcb94d061202a56680d6094e38fbfffa6f9ed50f9e7e8e0e24a6a64e1a79d7409/manifest9a3f635a236b059d0cf66014b9681a05f6392673dd9be389b76b006755ca122a, independent reviewd48083a4ae5dae1a807f15338d77b69fe1a6821a2d813a82ccd1fe3d80481801. Both arms samev4/IQ1/PW2/servera6b5; only default-OFF T1 budget flag differs. Three fixed real logit-task HTTP requests, full native wire observer, no tools/tests execution and no quality claim. Source proof predicts retained frontier8319/read19 for native length3072 versus historical STOP overshoot8321/read3095; actual OFF may not overshoot far enough, so benefit remains measured rather than assumed. Run222722 C0 complete/N1 active at update.
- Next: minimal PW2 boundary/live-frontier continuation for source-proven scratch/spare discrepancy; fixed4096 request pipe calibration at identical placement; then borrowed PP/refill/T1 routing as actual outcomes warrant. Full goal remains open; no T1 production proof fabricated from inherited heldout failures.

## T1 continuation — fixed-capacity PP calibration and HTTP budget mechanism (2026-12-05)

Root replay `analyze_t1_pipe_calibration.py` independently verified all56 raw archive files and80 wire requests from `t1-pipe-agentops-calibration-v2`, archive9d5ad57735e518c7056f0bae3e9691c963b42ce1bdb8466ba336b787028bacd1, manifest50af54ac7ce43e9629a77f5d985c93671dcdc0b9d146f392ddf4b874eab1e609. Same v3 ELF5c0, default CPU grouping, serial PW0/W2/spec2, roleON, ownedPP4096,16166 static slots,35047MiB cache, previous reserves. Warmups and detours excluded;30 measured requests in3 paired rounds. pipe768 control→candidate PP ms3076:[8610.4,8613.5,8616.0]→[6906.2,6912.4,6899.6],8338:[14087.4,14100.2,14097.7]→[12124.1,12131.3,12214.9]. Actualchunk1280/1792 matches pinned source plan. All3 pairs faster both histories, median changes−19.7923%/−13.9366%; next E2E candidate768. pipe1536/3072 slightly faster3076 but slower8338;6144 no reproducible3076 benefit. These are cold cap1 real AgentOps inputs, not sustained decode or quality qualification. First next-token differs8338 across plans; numerical policy and state/quality gates required. Boundary VRAM samples minimum2883.39MiB, not peak. Original v1 attempt stopped before GPU due observed busy/queued production; admission failure retained, no guard bypass. v2 used byte-identical input archive.

Root replay `analyze_t1_http_budget_screen.py` verified184 archive files,5 native legs per arm and SSE/usage/tool aggregation from `t1-pw2-http-budget-screen-v1`, archive945e5dc02f8a88e5f640d5d78fccfa3c8a518075e2841916e0ec16ab65d632bb. Same v4 ELF404b, IQ1/PW2, prototype servera6b5; sole flag deltaSTRATA_HTTP_T1_PW2_BUDGET_NATURAL_DONE=0/1. Third HTTP request: OFF3074 native tokens/cancel/STOP1 versusON3072/length/STOP0; exposed3072 reasoning IDs exact. Same8338-token wrap then OFFresume5243/read3095/PP9182.2ms versusONresume8319/read19/PP291.8ms. Total native PP15974.9→7115.7ms; HTTP59.813594097→50.080883442s(−16.2717%). Final tool calls and total completion3239→3170 differ. One diagnostic replay pair, no tools/tests executed and no tests-pass claim; part of wall gain is different final completion. SAVE IQ1 failed task never hit3072 completion budget(max2130), so this server mechanism cannot explain or repair that failure. Prototype remains outsideG/production.

Root source review and `t1-pw2-iq1-boundary-v2` distinguish observable speculative scratch from live target state without rewriting prior strict FAIL. v1 blocked beforeGPU because ckpt0 disables retention; retained receipt04214240e05d66f629f5ded0ebbaec0a2b363f087fdcbfc6e83f83c43d65998e. v2 input1873d1bb1880f5ce0db2456768c0c83d48e4d1ef64879b14a383d48e96a76ce3/manifesta7633aa3ef3c9f72aa2f15802d15332f66ec1bf1705a8a6b8abef35caaf8022c, root readbackb28c901815571f0d5c372efababcfeb92adbcffa12c0979ab98e3e0b2b3dcd1f. Hardware run active; no boundary PASS yet.

Independent routing reviewac2eba29de14fe9010166aede60ae7fa8737c05a946ad5165467fced20b00aa5 confirms ordinary dump-routing includes all executed target top10 IDs including resident hits/rejected rows, excludes bulk PP and unexecuted doomed layers; weights are placeholders ignored by make_profile. Existing563rows/layer C04-heavy trace is insufficient. New diagnostic static trace of3 established tasks then make_profile--base actual7f2...--reorder and clean profile-only heldout A/B is the next placement experiment. Same byte budget may admit different slot counts because native experts have variable payload sizes1,510,400–2,867,200B. No adaptive counters, no owner split change in this first experiment.

## T1 continuation — boundary proof, default PW2 task feedback, HC transplant build (2026-12-05)

### Completed PW2 boundary continuation

`t1-pw2-iq1-boundary-v2`, run225705, job0/lease0, actual I15 restore PASS.
Archive490d4fa3d0895a4e83792ddb9d270ceb29c7e90f19531f8053eb2c4e2e6c59f7,
303355bytes/88files,18requests. Root `analyze_t1_pw2_boundary.py` independently
replayed all inputs/wire/counters/state/snapshot evidence. Original dirty spare
was reproduced, all committed GDN/PLE/activeKV/tail/dead/completedpooled fields
remain exact, and block_pos/pooled_full converge after completion244/10260.
Live10258 was parked and actually remounted/read1 to10259, followed by block
completion10260; four-owner snapshot readback and native MTP rollback executed.
This closes the narrow source-scoped read-before-write continuation proof. Old
state-v3 strict physical FAIL remains unchanged; no universal raw-MTP equality,
new256K rerun, clean speed or AgentOps/production qualification is inferred.

### Default CPU PW2 heldout OFF/ON: preserve failure and identify changed input

`t1-pw2-default-heldout-v2` input88a3fe8b88a61d26fa61276e28dbbead426a989e939d991fba5bd93b4650fb96,
manifestd757ad5f16a4837480f54e2ef25ed7052ba4ee66d15925d342394b2e869fd745.
Run230151 completed both freshC0/N1 arms; job1/lease1 is a real frozen gateFAIL,
not a recovery failure. Raw2573dd16aa4286e7a84e1a91cfa17e59cba4dcecf0c2e2640b4375e5ef29394c,
3019785bytes/676files. Samev4ELF404b, PW2/spec6/W2, roleOFF/ON only; IQ overrides
absent/default2, owned4096, static15944slots, originalUD/HC194/INT8/reserves.
Canonical server/frontend and original12turn/4096token budgets/goldens unchanged.

SAVE: C0 passed13goldens at170.971476916s,12turn15tools4390tokens; N1 exhausted
12turns at128.889055303s,15tools4483tokens, no tests-pass timestamp. Both final
source50b3e7da29214790c907cb37d73d2111b2e8a03a320e2019d0e11bd5451d0337.
First10 canonical model responses/requests match. First non-ID input delta is
turn11 toolmessage24:4functionaddresses in unittest subtest names and2localhost
socketserver ports in captured_output. All other fields/tracebacks/outcomes
match. Both model turns11 repair SETLE→SETTLE; turn12 C0 invokesrun_tests and
N1 invokesread_file. This is a concrete feedback confound. It does not establish
role-view arithmetic regression, nor a successful N1 tests-pass time.

Logit: both7turn8tools0argumenterrors2edits5793completiontokens, exact trajectory
and finala306c58187e1cbf468cb2ddb66eb2b98fd058ee255431343aaf527f22bda2ab3.
Twelvegoldens passed174.092655850→132.191600089s (−24.06825%,onepair/counters).
Root additional unchanged-contract probes reproduce inherited TypeError for
unhashable bias/token instead ofValueError, and pairlistFalse warmcache incorrectly
accepting invaliddictFalse. GoldenPASS does not imply full repair correctness.
Native aggregate TG46.27860→73.43964tok/s includes different SAVE trajectories;
not a paired same-work speedup. No T1 production qualification.

Root analyzer `analyze_t1_pw2_default_heldout_v2.py` verifies all676archive files,
frozen manifests, HTTP/auth/actualELF, task/tool/test source integrity, nativeDONE
and actual pipeline counters. Independent feedback reviewbb67f9920b816cf57d2119dcf1cbc4f3946ad03944a50ddfb775633a0a16df67
confirms the6-field confound and preserves originalFAIL. New proposed module
`t1_diagnostic_feedback_v1.py` SHA4f98a5e7faceb59704f850fd8a4a84d175f26e76326d4b407e0209f699d5b7a3
normalizes only the exact frozen SAVE function subtest label and anchored
socketserverloopbackportdiagnostic, preserving4distinct callbacks bystableordinal.
Deepcopy/idempotency/aliasing/ledger/37negatives PASS. This has NOT been applied to
historical runs. Future integration must preserve raw result/receipt and expose
a separate model-feedback ledger; same policy botharms, unchangedtestassertions,
fixtures, budgets, outcome values and tracebacks. No golden/test budget edits.

### HC short/direct N4 ordinary T1: implementation and CPU build

Draft `t1-hc-short-transplant-draft-v1`: new strict defaultOFF
STRATA_UD_T1_HC_N4_SHORT requires validated CPU role-viewT1, fixed ownedPP4096,
4owners/split10/23/36, nativeBF16layout and oldSHORT1. NoLOOP/LoRA, borrowed/peer,
helper/CPUshare/padding/lowpart/FP16 modes. Uses existing exact N4 direct kernel
and call-scoped deadFP32lo; no newdeviceallocation or retainedscratchpointer.
It joins every childfuture even afterfalse/throw and drains allowners compute,
copy,KVstreams before failure propagation/release. DefaultOFF branch unchanged.
Source review5a00983774ee48449cc7efa61d1217d5d585a62aa7b10e71861eca77033b446b;
146actual-method hostmock checks including negativeadmission and exceptiondrain
passed ASan/UBSan. Temporaryhostbuild files cleaned. This is not GPUqualification.

`t1-hc-short-i15-runtime-v5` frozeninput9633fefb11df099674972ec7e0f4d2a72ba367c1c6c3019fec4b9ed73a2dd007,
manifest4255a6a660fc8e563131a6c458fe8bcde824523776fb429d7a397f4af154c0bf.
CPU-only build179.673274315s/job0/build0, noGPUdevices and productionstayedup.
ELF322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188.
Onlylibstrata_prefill.a changed (5cfb2a4faa8ee7b70b8e175dabc1c5c0cb32b29863b0ee5b17cbb9d85d87e3af);
engine/kernels/spec libraries remainI15byteexact. Existinghc_bf16_n4.cu.o
191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c byteexact.
Sourcereceipt7ebd122b66a6edb10ab8e4103bb783d162db2e3ab966edfe2f446437408ac27e
verifies original5100files and exactly3candidatesourcefiles. No newprecision orISA.

Nextfrozengate`t1-hc-short-state-v1`, inputea635b58b878c5db469ae45f0a4259ba4b5f7a4e8e790645a79450bc3fbe382e,
manifestfc0b9e98b3482b2cdd1e061648caefcd2a8501d031f5273c90cebe8bfa5c62ee,
27payloadfiles: B0v4/C0v5OFF/S1shadow/N1ON, allroleON/serial/defaultCPU/owned4096.
18requests each: actualappend32/97/141/405/512/4096 chain4957→10240, realactivation
fullwordfinite shadow, fourownerstate/firstlogits, STOPdecode/prefill+reset,
snapshotremount,16Klongfallback. HCcounts deriveactualPrefillT, factors20/26/26/24;
PPprogress known-verifierresiduals are not extraHCcalls. State/shadow timings
excluded fromperformance. Full256K/cleanE2E still separate. GPUgateNOTstarted.

### Routing capture admission and next work

`t1-pw2-default-agentops-routing-v1` frozeninput09b0452593fced53e414555e906b78ef20df4b212d3d8ecd58937a29b072d263,
manifest7e404ce02c0bce16d69b84f9caeb5765f462d76cc09c73da80d1db20e9b22edd,
154payloadfiles; independentreview9b385c92818786b2af471fa329733130b9dfb1938c185181763cc78bec2f69ad,
rootreadback79e7ab674ec0b2a7f378c7880c835f8850002b32cca9ee2c90e3de4d890822f2.
Three unchangedAgentOps tasks, v4/defaultCPU/PW2/roleON; onlynativeCLIaddition
--dump-routing/work/routing.bin. Sourceconfirmedexecuted demand includesresident,
misses,knownrows,rejecteddrafts andexecuteddoomedstages, excludesbulkPP. Fulltrace
kept; flushedDONEbyteoffsets andboundedwall/monotonic taskwindows exclude warmup.

V1 launch rejected beforelease because actualI15productionbusy=true/queued0;
no last-run/lease.exit orGPUexperiment. Rawjoblog73c70a8d52dccf9711a0bdbfec1cda03eb49350201c971aedc5df4d0ce8fd9b8
andadmissionfailure JSON retained. Preparedv2 is byteidentical inputretry, notyet
launched. Waitforidlewithoutstoppingotherrequests; thenexistingexclusivelease.
Goalremainsopen: HCgate/cleanlatency, feedbackstableAgentOps/pipe768E2E,
newroutingplacement, medium/longsustaineddecode andremainingactualcriticalpaths.


## T1 continuation — real HC shadow/state and stable test feedback (2026-12-05)

### HC T1 short/direct: actual GPU gate and root replay

The guarded v5 host transplant reuses the existing I15 N4 GPU object. Actual ELF
`322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188`;
N4 object `191849b285842c17dd3539a8a106e97e25aa9665dc47802daba1625f8fa64c8c` is byte-identical.
No new GPU kernel, precision change, device allocation or reserve override.

`t1-hc-short-state-v1`, manifest `fc0b9e98b3482b2cdd1e061648caefcd2a8501d031f5273c90cebe8bfa5c62ee`,
ran B0=v4 anchor, C0=v5 OFF, S1=v5 real-activation shadow and N1=v5 ON.
All arms use ordinary serial T1, native MTP W2/spec2, default CPU grouping,
fixed owned PP4096, static old profile, split10/23/36 and unchanged assets/reserves.
Run `mtp-serve-run-20261205-235411`, job0/lease0, selected I15 restored with
actual ELF/healthy/authenticated smoke/unauthenticated401 receipts.

Root independently replayed every archive file, actual input IDs and wire DONE,
tokens, accepted/offered, cache/resume/read, PP partition/streamed counts,
all four owner state hashes and binary first logits. Result:

- 72 requests, 256 noncancelled owner fingerprints and 68 first-logits files exact.
- S1 compared 1,044,096 FP32 output words on real T1 activations, no mismatch.
- Actual short T values:96/140/184/240/404/511. These are native projection rows,
  not the user append sizes32/97/141/405/512/4096.
- Both S1/N1 take the direct path1,056times and retain1,248 long-shape fallbacks.
- Each owner records16 drained runs, zero requested device scratch and release.
- STOP/decode and interrupted64K prefill followed by exact fresh resets pass.
- Parked10K remount, prefix reuse and all four snapshot readbacks pass.
- Completed cold screen16K; this packet does not replace full256K qualification.

Only unused KV page-tail `stale` is excluded as in the original oracle. Physical
`pooled_full`, `block_pos`, raw MTP and `ss.R` remain in strict comparison.
Raw MTP is not claimed to be a canonical live frontier; `ss.R` is session/prefill
scratch, not verifier final_R. State/logit/shadow observers contaminate timing:
**no HC speed improvement is claimed from this gate**. Next HC experiment is a
same-ELF clean OFF/ON repeated comparison, followed by E2E if useful.

Raw176files/62,135,960B:
`t1-hc-short-state-v1-receipts.tar.gz`, SHA
`2c096c697cb00e45cd0a9c57b17fc18ff5395bf62636eb11ad3000146a944d94`.
Root reproducible analyzer `analyze_t1_hc_short_state_v1.py`, result
`t1-hc-short-state-v1-root-analysis.json`, SHA
`41581e878528409de0f6eb209bd8031ea1be3c7cf75b67821dabb68c6c2446c1`.
The first collector timed out after60s during archive transport only. The same
sealed archive was collected and SHA-verified using `collect_t1_existing_archive.py`;
no GPU rerun, archive mutation or source change was needed.

### Narrow diagnostic normalization: new fixture, unchanged tests and budgets

The previous default CPU heldout result remains FAIL. C0/N1 produced identical
SAVE final source, but actual inputs first differed in turn11 by four function
addresses and two loopback ephemeral ports from run_tests. The frozen original
raw results, model trajectory and tests-pass/turn_limit outcomes are not rewritten.

`t1_diagnostic_feedback_v1.py` SHA
`4f98a5e7faceb59704f850fd8a4a84d175f26e76326d4b407e0209f699d5b7a3`
normalizes only the anchored frozen SAVE subtest label and anchored socketserver
loopback diagnostic. Ordinals preserve the four distinct callbacks. Tracebacks,
outcomes, sources, semantic strings and all unrelated data are unchanged.
Independent37-negative-case review and root replay are byte-identical.

Feedback fixture v2 manifest
`f0d949cfb2f1279b64be311ef1433841026cedd354f39b964024f3c40455ac13`,
harness `85e29cdc4678147298466e0c5bbe94487c448d0a9bbcd408537ca5dde99a15c8`.
Actual CPU-only qualification `t1-heldout-feedback-qualification-v2` completed0
in13.453s, reference13+12 tests PASS and both original mutants FAIL.
Run SHA `120e581630ad5b2bfbfa561fee4118443ef4dce031ac2c560351a2d11f6d5b8b`.
No GPU/model was used for this fixture qualification. Original goldens, issues,
source bundle, sampler,12turn/4096token budgets and timeouts are unchanged.

Raw tool receipts are written before normalization. Each run_tests model-facing
result has a separate transformation ledger and hashes; raw/model trajectories
are separate. The packet replay checks each actual subsequent request against
the recorded normalized feedback. CPU qualification is not model qualification.

`t1-pw2-feedback-pipe-heldout-v1` frozen input
`b757ef30c2d3193f390e4fb753ff0c4ecb6f7510f6da985ebeb5d870d6b6d416`,
manifest `a593b12f0a79657e1031dc22d337e320fc883d02c0413badfb82f8123f273601`.
Fresh C0 role OFF/pipe0, N1 role ON/pipe0, P1 role ON/pipe768 use the same v4 ELF,
default CPU grouping, PW2/spec6/W2, old static15944slots and owned4096 capacity.
C0/N1 retain the strict observed comparison, including native counters. P1 is a
separate numerical prefill policy; token/state equality across pipe is not claimed.
Host readback PASS; independent review pending; no model run with this fixture yet.

### Next live evidence

Routing v1 was rejected by the unchanged idle guard before any GPU lease.
Byte-identical retry v2 started after the HC restore, run20261206-000703.
It captures executed verifier demand on the three original AgentOps tasks,
including resident hits/rejected drafts/known rows, not bulk PP or accepted-only demand.
External PW2/default CPU kernel/API/DMA profile preparation is in progress;
internal VERIFY_PROFILE is deliberately absent because it changes ordinary fusion.
Next decisions use those measured critical paths and the feedback-stable pipe E2E.
HC performance, sustained medium/long decode, optimized T1 placement and full
production qualification are still open. T2 remains parked and recoverable.

### T1-8 — actual default-PW2 external profile and honest coverage boundary

Profile-v1/45s: native14requests completed, but CSV stopped3.859817126s before
the final append DONE. Frozen FAIL and raw archive985bac323a5df80adab0c1c20b4bf7ffca3c45a5f45ea7100fd3b3490d2fa430
remain; no full append attribution is taken from that trace. V2 changes only
attach duration45→60s and matching admission, leaving runtime/inputs/observer
settings/lease unchanged. Inpute0960a0a520ef40917beee29dadc3d22361652e0a7f0584c7dbce1a01da6bc14.

V2 run002807, raw8407eefb8c97f7b366b9a9ad6976b2d2dea25f98448b7121f914e3f3f02510ac,
34,180,285B/122files. Both processes naturalQUIT0. Original job/lease1/1
preserved: last API was117588ns AFTER append DONE, rejected by0<=delta<100ms.
Source generate.cpp17818/18039 and kv_stream.cu274 show DONE precedes primary
QSA KV counters; two observed hipMemcpy/copyBuffer correlations1520049/1520050
are precisely that post-DONE diagnostic tail. Root analysis permits signed
abs(delta)<100ms only after this proof; original45s gap still fails. Raw is
unchanged. Selected I15 actual ELF/auth401/healthy/text smoke restored.

Root replay a451077e8851040cf3a6606370b1ea67d46557e4ee611cdc6217748688dc7039
and interval02982f7ec0e99d1c32b6280bf1c0cda6265ffab77d7b98d0b5aeb2afe6debd07:
14 native requests, input IDs/output/MTP/prefix/PP signature exact; physical
executed cache counters differ under tracer, explicitly retained. C04 clean
PP1967.5ms/TG6018.2ms/512tokens85.07527TG; append97 clean PP1834.4ms,
TG1559.8ms/128tokens82.06180TG. Tracer TG overhead+16.184%/+14.835%; after
detach C04 difference+0.277%. Attach boundary VRAM/GTT delta0 on all owners.
CLEAN is attach-eligible without an active profiler, not a fully uninstrumented
normal-runtime timing guarantee.

Target C04 emitted decode6957.846ms: compute union5989.902ms, all-kernel union
6876.593ms, no traced kernel/copy81.253ms, control-without-compute886.691ms.
Mostly two owners overlap; four-owner concurrency only6.019ms. This is interval
evidence, not a causal DAG and not independently removable CPU-wait time.
Main observed compute families: signedQ6, HC fused read, Q8, IQ3XXS expert GU.
Their unions overlap and must not be added as wall time. Register/LDS/scratch
are dispatch metadata; no measured HBM bytes, PMC occupancy or spill traffic.

Correlation-scope replay8d6f61aff57b1fa14050c65f9e711bea44cffd34c0f5cc4179e9cb618284b5c4:
both target PP/decode windows have bidirectional launch/kernel correlations,
all4owners and no kernel-before-API.425 unmatched launches occur only in the
non-target prime6747/equal-prefix3185 PP (283/142). Do not claim complete
attribution for those PP segments or universal zero-loss SDK capture.

### T1-9 — executed AgentOps routing and conservative static profile candidate

Routing-v2 run000703: raw1d5f98810cf85f4edc7a0f06724d7e54f325978c601fddd7ca374654e8cf6a05,
20,283,353B/606files. Rootfd0728ec890944b38607208dc2726c953203ae09d1cfffb0b414d0b3116856fa
replayed85,251,408B routing.bin/88Brecords, excluded336warmup rows, retained
968430task rows/9684300expertIDs across48layers. Includes known/rejected and
already-executed doomed verifier rows; no bulkPP or accepted-only claim.
Native DONE counters have a different denominator from row-entry frequencies.

Original tasks under tracing: parser118.04587s tests-pass/5658tokens7turns8tools;
tokenizer102.23948s/4154tokens7turns10tools; runconfig135.98933s elapsed,
5310tokens12turns12tools, turn_limit, no tests-pass. It read/searched for9turns,
ran failing mutant tests at10, edited at11/12 and never tested the final patch
within budget. All failures and budgets remain unchanged. No clean speed or
three-task aggregate tests-pass claim follows from this routing run.

Candidate A/t1-profile-transplant-v1/expert-profile-t1-layer-preserving.bin
SHA1f7aa0949e310394dba2da8a289184ba1893d77993b06cdb4399492435b0cfcd;
old deployed profile7f2f9d76, not the repository default data profile.
Exact Fraction ranking sums normalized demand equally per task/per layer;
ties keep old global rank. Replace only IDs inside each layer while preserving
the entire old layer sequence and every owner byte-budget prefix.2231resident
pairs change, owner replacements344/656/638/593. Owner slots4271/4026/4098/3549;
requested native payload bytes9459891200/9384524800/9300428800/8098073600 remain.
All48 blob sizes independently checked against native type/block geometry.
Requested payload is not total physical owner VRAM; actual admission still gates.

Offline old→LOO misses: parser180460→107071(−40.66774%), tokenizer139971→61775
(−55.86586%), runconfig221361→134024(−39.45456%). This is held-out-task demand
replay, not hardware generalization or throughput. Actual routing may move when
CPU/GPU placement changes arithmetic. No new quant, weights or reserve change.
Independent review and root repeated replay bothSHAf122a039efe6b8060d85c1d28b323332d24a3b8fa23726850d703cf997cf7f94.

Clean native old/new/new/old packet t1-profile-transplant-native-v1 frozen:
input1608e2b9e92cc92dc14135e3233a8c932d515d084e6a5546c0c11eb3dc9d956a,
manifest39e46fa117d0f9d2eb2726ef89dccddca14b06cb280cd5a8c1251ac48dcd3fee,
root reviewe53c640402048159c4e1fcfc669cb1dd4a02ae4fe94c55353d9121705f80e331.
Same v5 ELF, all HC flags OFF, only static profile argument changes.14requests
per fresh process: warmups,C04/512,C01/256,append matrix/remount,cold16K. Actual
proc profile argument/hash/slot geometry and unchanged reserves required;
cross-profile numerical trajectories recorded, within-profile repeat checked.
This packet has not run yet; original unchanged AgentOps/heldouts follow if useful.

Memory donor source audit t1-memory-donors-source-audit-v1 pins exact consumers,
no-op gfx906 GEMM workspace, nonTABLE native RoPE and foreign PLE owners1–3.
Requested potential620430336B total, not measured T1 backing or speed. Keep
old admission pressure and ordinary late lifetime boundary; no guard removal
or live KV aliasing. Audit66271b98f6c250427a5d9d8623802cf0424cb9435ed9df229e2a578ca5eedff3.

Do not repeat old HC DCOL/spill-elimination or Q8_OUT_R2 solely because T1:
historical exact component gains already had tiny E2E impact. New T1 profile
must justify a materially different whole-block or arithmetic-preserving
activation/weight reuse hypothesis. Existing KNOWN_PP4 remains an unmeasured
T1 scheduling opportunity for admitted7–64short-read rows; capacity6 is not
six MTP drafts, and its6-row CPU role-view fallback needs separate attribution.

### Stock T1 — stable-feedback PW2 heldout, exact application and numerical pipe result (2026-12-05)

Frozen t1-pw2-feedback-pipe-heldout-v1 input
b757ef30c2d3193f390e4fb753ff0c4ecb6f7510f6da985ebeb5d870d6b6d416,
manifest a593b12f0a79657e1031dc22d337e320fc883d02c0413badfb82f8123f273601.
Run mtp-serve-run-20261206-003912; archive
a32ac358adeb3cff0159ca20361c39922cb96f9fe358dc904e8f2e608b207085,
5,092,046B/1105files. All three native processes exited naturally0; six task
golden runs PASS in original12turn/4096token budgets. Job1/lease1 is retained.
I15 actual ELF/auth401/healthy/text smoke recovery passed.

Independent review26a1520c982d8fc138a0137eca932bd25a4b7541173e1bd23000e3ed4ba74ee1
was reexecuted by root with full1105raw/164payload closure,56actual requests,
31351SSE events, normalized-feedback/next-request linkage and final test hashes.
Root report t1-pw2-feedback-pipe-heldout-v1-root-analysis.json SHA
0a87b280f370f93b8d7f86ce70ac6aeb1510b5e72ce7013c1689e55dee898590.
Reproducers analyze_t1_feedback_pipe_root_v1.py,
review_t1_feedback_pipe_result_v1.py, probe_t1_feedback_pipe_semantics_v1.py.

C0roleOFF→N1roleON, samev4/PW2/defaultCPU/old15944slots/owned4K/pipe0:
SAVE169.673251197→130.771010629s; logit174.388330509→132.729603241s.
Total344.061581706→263.500613870s,−23.414694380%. Actual model history,
responses, final files,10119completion tokens,19turns,23tools,0argument errors
match. Opaque tool-call IDs are consistently renamed while every call/result
link remains checked. This is one fresh pair with existing decode diagnostics,
not an ABBA confidence interval or a comparison to T2 on the same trajectories.

The recorded driver failed because server.py parses INFO prefill_pipe as int,
while driver.py154 compares it with str. A second strict-comparator result
is also FAIL:20/21DONEs differ in hits/lookups. Generated/prompt/finish,
accepted/offered, reuse/read, chunk/experts_streamed and other nonperformance
fields match. The existing source counts every serviced A/B/D routed entry;
dooming skips remaining callbacks and undo restores target state without
rolling back host accounting. Timing-dependent executed speculative work is
source-consistent with these deltas; no per-delta exact kernel attribution
is available. Frozen comparator is not rewritten into full exactness PASS.
Separate same-policy owner-state and followup gate is mandatory.

Both C0/N1 final SAVE50b3e7da passed13goldens and16 bounded semantic checks.
Both logit a306c581 passed12goldens but21/29separate probes: outer-shape False
collision, nested-unhashable TypeError instead of ValueError, and signed-zero
cache/engine-transport collision remain. These are identical stock outputs,
not a role-view regression; perfect task correctness is explicitly unclaimed.
Original tests, budgets and source outputs are untouched by the probe review.

P1roleON+pipe768 passes both goldens:134.175823934/152.096084109s,
total286.271908043s, +8.641837238% versusN1 and +3141completion tokens.
Both tasks first diverge at response3 with identical input. P1SAVE61da5555
passes16/16probes; logit b41e807d passes29/29and bounded/equal-hit/copy checks.
Its improved final logit code does not establish universal quality superiority,
and the selected AgentOps sample shows no speed win. Keep numerical pipe768
as a donor/long-prefill policy hypothesis; first runtime baseline stays pipe0.

### Stock T1 — default-PW2 functional gate and first release preparation (2026-12-05)

Frozen t1-pw2-default-roleview-state-v1 input
c77671f206133f38eac23cc0315e31a0064c6072abfa18f16ef75871ea3a4444,
980279B, manifest f6f5049bc1bafd94dc7c4a94068e57592cfc0bd09971e949c7d101ce044a4f2b.
Root readback0c5ad0aa1f50ecc204749238e2f0296772cda1ac75c3b47d15014301dd5532a8
replayed65old native requests and224owner observations as observer preflight,
not new qualification. Actual run010705 is in progress,46requests planned.
Only role flag differs; normal/forced comparisons are matched across arms.
Normal versus forced CPU grouping is diagnostic. STOPckpt0 is compared only
with matched STOPckpt0, followed by exact cold resetckpt1. No first-logits,
universal raw MTP, perfect physical backing or clean timing claim.

Versioned canonical/release tooling A/t1-pw2-release-preparation-v1 selects
v4ELF404b3d41/source5ae295aa, preserving all fourI15libraries/device code.
Only host admission adds captured last-owner PW2/spec6 to existing serial
shape. Default remainsOFF. Draft requires completed actual state gate,
stable-feedback application/frozen-test nonregression and explicit stock model
limitations; it does not fabricate all-AgentOps-perfect or erase routing
runconfigturn_limit12. Old v3 draft and failed receipts remain unchanged.
Source packet retains full canonical tree identity; source.diff reviewed bound
is256MiB because committed old checkpoint already needs61,158,943B, others32MiB.
No proof/build/deploy yet. Existing authenticated idle/exclusive lock, STOP/drain,
read-only immutable release, fresh memory cache, actual binary/Python identity,
sampled/reasoning/parser HTTP smoke and automaticI15 rollback remain required.

### Stock T1 — default CPU PW2 state qualification completed (2026-12-05)

Run mtp-serve-run-20261206-010705 completed46requests/naturalQUIT0both,
job0/lease0; actualI15/auth401/healthy/text smoke restored. Raw archive
0269bafeb5d58a97c54253094b1ef28c0e7895b3fdeeda809b79cd4bd2bc536a,
2,742,864B/136files. Root replay46wire requests/176owner observations,
report t1-pw2-default-roleview-state-v1-root-analysis.json SHA
8f54e451e1ffb60fa5a605e6d7ccc09931a3c17c42e1e51eb6e202e27d7639b0.
Analyzer/proof source independently reviewed, receipte20aa2b05f6ddbf7191d95b6f89b85d3450c4fecc0deaddbdce9e5812187b813.

Samev4ELF404b3d41, default CPU overrides absent, PW2/spec6/max2, old15944slots,
ownedPP4096/pipe0/reserves unchanged. OnlyroleOFF/ON differs. Botharms have135
forced nonterminal wrong-guess witnesses. OFFrolejobs0, ON89337. All21matched
noncancel requests have exact target tokens/text, MTPaccepted/offered, reuse/read,
PPpartition and committed GDN/PLE/QSA state on all4owners. STOP async common
prefix and exact reset/followup gates pass; live prefix+parked snapshot/MTP-ring
readback pass. 64K/256K answer exact semantic25tokens, not sustaineddecode.

Raw differences are5observations onowner1: snapshot-append405 block_pos/stale/
pooled_full and snapshot-live-L10259 block_pos/stale. Committed core is exact;
remount canonical pooled backing and completionL244/L10260 match. Source
write-only block_pos and overwritten spare behavior retain prior pinned proof.
No universal raw-MTP/physical-memory equality or first-logits claim. This is
the corresponding same-policy host optimization gate, not a PW0/PW2 arithmetic
equality assertion. Normal/forced tokens also happened to match in this run,
but that cross-scheduler equality is not required or generalized.

Boundary minimum freeMiB OFF3190.957/3012.230/3023.051/2943.492 and
ON3190.980/3012.348/3023.098/2943.523; these are sampled boundaries, not peaks.
Instrumented longPP:64K57281.5→57298.9ms,256K219638.9→219645.9ms; no PPgain
claim from the role-view change. Long decode contains only25semantic tokens.

First release is scoped as a usable ordinary stock-T1 runtime baseline with
exact role-view nonregression and preserved model limitations. It does not
claim every AgentOps task correct, all traces exact or T2productivity parity.
The original v3 perfect-heldout draft is preserved, not forged into PASS.
Current root proof pins actual state and all frozen test outcomes; main commit,
canonical CPU build and actual authenticated selection are still separate steps.


## T1 production R1 — canonical main build and authenticated cutover (2026-12-05)

Runtime main9b506394674ac6165c06005c78295221365a50fa, tree32cbe1fec360a02a3d009ede407ccf14657a0e75.
Only runtime source delta remains generate.cpp5ae295aa; all nine static archives are
byte-identical to I15 and isolatedv4; target ELF404b3d41 is the qualified candidate.
Canonical source archiveeee70e36/source manifestb9ee3fd8 covers5244files and148paths
changed from I15, including curated evidence. No worktree bytes were used.

The first CPU build linked the correct ELF but its observer rejected nine actual
archives because it assumed a four-archive set. Original exit1, full log, source
parity and unchanged production identity remain in canonical-9b506394674a/failed-build-v1;
root report844947d8. Versioned observerv2 pins exact names/hashes for all9current,
I15 and isolatedv4 archives, retaining original four-library receipt ABI. Independent
source review77680d51. Fresh v2build26.908152s PASS, noGPU/network/production change;
build receipt83dd10f849f6ea79dcd7100e2626a81876660163a92f042b09d299620efcfd29,
source receiptfc509d73dec93aa8384c822ddc4af90b3a5f212eabd0a7cceffc87a8ad1944b8,
source tree661234a84d7c48fe9cf24aaded30e65a253f8f046545fdb8cd212a82d1559426.

Immutable release preparation retained exact original weights/tokenizer/HC/MTP,
old15944-slot profile and reserves; copied canonical engine/server/frontend.
Root qualification bundle1ea0ea73 pins all original hardware gates and explicitly
retains old observer/accounting FAILs and inherited stock-model limitations.
Production tools manifest4ddca5fd; release qualificationb54a35d8, configb6bc36d5,
compose3ca29cf1. Actual amude stratactl01b0dced differs from NCopsd90a216f only
by omitting --loop-adapter path validation; stockT1 rejects that argument, and
idle/STOP/start/locking/probe/smoke source is unchanged. Reviewe77016e3 preserved.

Cutover R/deploy-stock-t1-9b506394-v1: deploy0/job0. Actual native process, readonly
Python/ELF mounts, exact policy, slots4271/4026/4098/3549, logical48/owners4/MTPW2,
healthy/authenticated/idle and401PASS. Sampled alias response19tokens/stop;
reasoning budget32/max128 produced visible content and length128. Anthropic quoted
tool-markup count69 vs legacy66 as expected. Before/after-smoke and extra rootlive
identity all SHA9b19bb334badfa36e3f20a2d2eb2d4901ac423d4030c3461eee6cdfaf0cdf348;
HTTP smoke3940e06f4c117dded7f1468d675df0deec06b6b9b72682524047a8cda3ee43dd.
Deployed2292131d49b24255022faffd3686c7bab1c49cb2e7d566c30bcc619e7fe98133.

No T2 conversation snapshot import, no system/clocks/voltage/reserve changes.
Explicit I15 rollback compose is retained; new experiment leases bind actual T1
deployment/config/compose/tools and must recover T1. R&D remains active: HCshort,
new T1 routing placement, known-row pipeline, real sustained medium/long contexts,
then the next measured critical-path hypothesis. First deployment does not close
the goal and does not claim that 2000PP/100TG or T2 AgentOps quality was reached.
All operational receipts and reproducer sources: A/t1-pw2-release-preparation-v1.


## T1 R1 — HC short и новый expert profile: завершённые native screens

Production остаётся9b506394/ELF404b3d41; экспериментальные flags/profile не включены.
Полный проверяемый checkpoint: bench/results/2026-12-05-gfx906-ud-stock-t1/rd-after-r1/README.md.

HCsame-v5OFF/ON/ON/OFF:56requests, всеinputs/outputIDs/text/MTP/reuse/PPpartitions exact.
Original strict harnessFAIL(job1/lease1):20cache_hits/lookups differences, включаяOFF/OFF,
сохранён дословно. Preregistered rootcb6b509e и independent41dad6c3 подтверждаютcore
equality без universalhidden-state claim. Actual4owners/T96,140,184,240,404,511;
768direct/864fallback perONarm,12drained preparations, HCrequested scratch0.
C04shortPP1964.10→1899.05ms(−3.31%); C011705.50→1637.90ms(−3.96%);
append972224.60→2161.60ms; append4053930.90→3889.75ms. Две пары, неCI.
C04TGtime+7.9/+23.2ms, C01−48.1/+15.9ms: decodegainнет.
Cold16K19978.10→19980.25ms: longPPgainнет.
Archive8dbf2138b374923b4378f106eb9641b7aec1e29f67ea5371fb8a85caf6034070,
1018492B/166files. Следующийgate currentPW2 state/forcedrollback/STOP/reset/remount64/256K,
затем frozenAgentOps. Stockcheckpointcuts могут отличаться отckpt0cleanmatrix:
observer нужно выводить изactualcuts, не переписывать input ради ожидаемогоT.

Layer-preserving profileold/new/new/old:56requests/job0lease0, everywithin-profile
repeat exact, actualcmdline/profilehash/ELF/15944slots verified.2231resident replacements,
полныйlayerorder/requestedgeometry неизменны. Profile1f7aa094 вместо7f2f9d76, allHC0.
C04cap512TG85.37→88.76, PP1963.60→2083.15ms, wall7961.73→7852.50ms.
C01cap256TG84.33→86.56, PP1753.35→1833.70ms, wall4789.41→4791.86ms.
Append32PP2277.40→1988.00ms; append972255.70→2134.95ms; cold16K19979.25→19975.00ms.
CodingIDs отличаются впервые338/193; это numericalplacementpolicy, неexactkernelopt.
Нужны реальные frozenAgentOps/heldouts/tests-pass/tokenwork перед selection.
Archive002e543bde1b8ec8d1e8fe5cd4bcff6d249033f8562d5046af5781998ba7ef41,
1325455B/185files; root465700de. Нового longPP ceiling этими опытами не достигли.

Оба завершённыхlease восстановили selectedT1R1 actual404b с exactcompose/config/args/env,
authenticatedidle/401. I15explicitrollback сохранён, автоматически не выбирался.
KNOWN_PP4v1 заблокирован доGPU: safe tar data_filter нормализует NC0664→0644,
а новый frozenobserver ошибочно сравнивал modes дословно. Version2 сохраняет
path/symlink/hash guards и canonicalsource modegate, меняет толькоschema/envelopecheck;
driver/wire/checks/inputs/lease bytes exact. KNOWNv2 inputf91aaf0e, rootreviewac9fabbd;
hardwarev2 затем остановился на первомOFFcontrol из-за fixtureoracle; описание ниже. Трудоёмкость дальнейшихP1/P2/P3 гипотез не закрывает цель.


### T1 R1 — сохранённый KNOWN control FAIL и HC statev2

KNOWNv2run022159: native8DONE, observer7rows, candidateONнебылзапущен.
Последнийrequest былнеread97: normalconversationcache выбрал6839checkpoint вместо
current6747live. Actualread5/chunk0/streamed0; sourcegenerate14612–14635 выбирает
более глубокий совместимыйparkedstate. Runtimeнеисправляемрадиbenchmark.
Следующаяfixtureизолируетpositiveappend32 иnegativeappend97 вfreshprocesses,
с темижеactualAgentOpsIDs/бюджетами/cachepolicy. Originaljob1/lease1 иfullraw
8f1e6e0225dee78027680b43c1ba8ca6dcb62840f18fd9ef8c305a8a69a235b4/1317300B113files
сохранены; root919b8212. SelectedT1R1 restoredactual404b/authidle/401.

HCstatev1blockedbeforeGPU: checkpointedC04 фактически234+6, append405398+6,
а неckpt0sizes240/404. Независимыйreviewf8b49039 иrootactualsource/raw
подтвердилиshortT184/234/240/398; guardsпринимаютunpaddedT1..512.
HCstatev2сохраняет23requests/arm/semanticgoldens/budgets/statecompare,
исправляеттолькоobserver/metadata иimportтогожеff86tokenizer изfrozenpacket.
COMMITTEDdead остаётсяexact. Input5f05159196d88de02c7ee35fe0d2ec35c5f59c0544b6fd58c0f62d27059c0392,
906298B64payloads, manifesta82c4b9a47f6fe765bf31a046913bf1bf51f7e2c6121738ad998889503f95fe9.
Root62a7537a иindependent7f7de8a5 source/hostPASS; hardwarelaunchedPID2016878.
Триfresharmsselectedv4B0/v5C0OFF/v5N1ON, всеroleON/defaultCPU/PW2,
forcednonterminalrollback/STOPdrainreset/liveprefix/remount64/256K. Результатpending.


### T1 R1 — HC matched state завершён, KNOWN_PP4 short-path gain, longPP profile

HCstatev2 run023200 job0/lease0:69native requests/264owner-state observations,
триfresh arms canonicalR1v4, v5HCoff, v5HCon; roleON/defaultCPU2/PW2spec6W2/old15944.
Все23requests/arm, fullIDs/finish/MTP/prefix/PP и committed four-owner state exact.
Forcedrollback, STOPdecode+PP/drain/reset, continuation/live remount/boundaries,
cold64K и256K semantic probes PASS. В этом run rawdifferences0; это не универсальный
claim равенства stale/physical backing или всех rawMTPcells. Heavy state observers:
timings не использовать как cleanperformance. ActualHCdirect1152/T184,234,240,398,
longfallback8544; requestedHCscratch0, shadow0,17drains/owner.
Archive58b88c6029e46dab4d300daeadade6f1c6564505817cb67ac0b15f26eed1f8a3,
3546369B/150files; root7a5f18462de60d43fc8f621a386ac584d2105d2a15a52af096b36ad213f87e82.
Selected T1R1 actual404b restored/authidle/401. HC code integrated byte-exact frozenv5
patchb4a65054 in generate.cpp/prefill.cpp/prefill.hpp only; no runtimecommit or promotion
before the frozenHTTP gate. Integration receiptc4b61583.

KNOWNv3 fixed fixture isolation, not production cache semantics:8fresh native engines,
positive32 and negative97 separated in each OFF/ON/ON/OFF arm.36requests/job0/lease0.
Same canonical9b/404b, defaultCPU2/PW2spec6W2/roleON/old15944, onlyKNOWNflag changes.
Full logical input/output/text/finish/MTP/prefix/chunk/PP exact acrossfourarms.
Physical cache/work counters retained separately as preregistered before timing.
ActualKNOWN width6 peak2..4, prime[6749,6811), append[6812,6839), stop0/reachedend.
Positiveappend32 resume6812/read32/chunk0/streamed0; negative97 resume6747/read97,
bulk92/streamed>0 and noKNOWNdispatch. Production cache policy unchanged.
Two paired repeats, noCI: append32 PP1534.85→1252.15ms (pairs−17.11%/−19.69%),
TTFT1565.57→1282.82ms, wall2469.65→2185.66ms (−10.62%/−12.36%).
68outputIDs and MTP30/37 identical; no sustaineddecode improvement claim.
Prime6812 PP15274.05→14738.05ms because its62-row tail is eligible.
Negativeappend97 PP1752.05→1761.05ms/wall3318.43→3319.44ms: no consistent gain.
ControlC04cap256 PP1962.40→1959.90ms; TG3033.75→3043.00ms, no gain.
Archive58ba714ce687cc133fcbcb059971659a511f344963d123689933378286db151d,
1728253B/247files; root74d5e4f67214d3f92defe08964be2f4013194961baf64cfeaf176220027e5898.
SelectedR1 recovered actual404b/config/compose/authidle/401. Original v1/v2 failures
remain preserved. KNOWN state/partial-STOP/256K/HTTP quality NOT yet qualified;
production flag remains0.

Next packet longPP-agentops-profile-v1: actual currentT1 runconfig turn11 reconstructed
with pinned production renderer/tokenizer to15635IDs; previous receipts did not record
inputIDs, so historical ID byte-equality is not claimed. New IDs frozen, native diagnostic
cap512/ckpt0/default sampler, twofreshCLEAN/TRACED, first4096/8192/12288/15634 PP cuts.
Attach60s, existing signed terminal fence, exact source/build/lease pins, no internal
state observers. This is native profile, not a replay of fullHTTP task or tests-pass.
Input18ac14ba1688adf34445fa92ae741a63e874a4e55fbd18b8138b7969fe31b4f9;
rootreview5d9c572f/independent543bc159. Actual profile pending at this checkpoint.
Queued HTTP HC/profile heldout60675ecd: threefresharms v5HCoff/oldprofile,
v5HCon/oldprofile, v5HCoff/newT1profile. Original SAVE13/logit12goldens,
budgets/sampler/normalizer unchanged; full native observer and original semantic probes
preserved. Rootreviewd402688d. Profile is a numerical-placement candidate, no crossprofile
bitwise oracle and no task-quality claim before actual results. All GPU work sequential
under selectedT1 lease; no I15 automatic recovery.


### HC runtime qualified, placement rejected, longPP profile completed

Current selected runtime remains T1 R1 until the separate canonical build and deployment.

The existing N4 arithmetic now has a guarded ordinary T1 owner path. It reuses
dead call-scoped scratch, requests no new HC device storage and drains all owner
streams before reuse/release. No new kernel, model weights or numeric format.

Serial shadow:1,044,096 actual FP32 activation words exact,72requests, four-owner
committed state and68first-logits dumps. Current defaultCPU/PW2 state:69requests,
264owner observations, v4→v5OFF bridge and HC OFF→ON exact, including forced MTP
rollback, STOP/drain/reset, live and parked remount, physical block completion,
64K and256K. These are scoped committed-state gates, not a universal equality
claim for every inactive raw MTP/QSA backing cell.

Native clean ABBA: both paired short prefill measurements improve, C04−3.31%
and C01−3.96%; no long-prefill or sustained-decode speedup. Original strict
cache-accounting FAIL remains a FAIL. Its separate preregistered logical replay
passes; timing-dependent serviced/doomed work remains in raw receipts.

Matched frozen HTTP HC OFF/ON: both SAVE and logit-bias tasks pass unchanged
goldens, with identical10119completion tokens,19turns,23tools,0argument errors,
normalized actual requests/responses/final files and full native input/output
IDs (including drained tokens), MTP/prefix/PP. Tests-pass264.633899→261.640317s,
−1.1312% in one fresh pair. No confidence interval. Native observer I/O is inside
HTTP wall; startup is outside. Actual HC direct672calls, T93/95/96/100/214/335,
21drains on each owner, zero requested HC scratch.

The two HC arms retain identical existing semantic defects: logit21/29 frozen
probes, SAVE16/16. Runtime equivalence does not imply a perfect generated fix.
Root qualification7605748f revalidates1679raw files across four archives.

## New expert placement is not qualified

The new profile used the same15944slots and per-layer allocation geometry,
replacing2231resident pairs. Native coding throughput improved, but numerical
CPU/GPU dispatch changed trajectories. In frozen HTTP SAVE reached12-turn limit;
logit passed124.997909s. Full-suite tests-pass is null, not a partial speedup.
Final SAVE source passes16bounded probes, but no successful test run after the
last edit occurred inside the frozen budget. Logit passes28/29 probes: eight
improvements and one lost reverse_order_valid_dict case. Pass-set containment
fails. No golden, model budget, output or original combined FAIL is changed.

## KNOWN_PP4 actual short-path gain, qualification incomplete

Eight fresh R1 processes, OFF/ON/ON/OFF with positive32 and negative97 isolated.
All36requests match logical input/output/text/MTP/prefix/PP. Actual width6 path
uses [6749,6811) for the prime and [6812,6839) for append32. Two pairs:
append32 PP1534.85→1252.15ms, TTFT1565.57→1282.82ms,
wall2469.65→2185.66ms; negative97 and sustained decode do not improve.
Owner-state/partial-known STOP/drain/reset/remount/256K/HTTP gates remain pending.

## Real long AgentOps native profile

Actual current T1 runconfig turn11 was reconstructed with pinned production
renderer/tokenizer:15635input IDs,512output IDs, native diagnostic sampler.
Historical receipts did not record input IDs; historical byte equality is not
claimed. Clean PP24273ms=644.131tok/s, TG7336.7ms=69.786tok/s,
TTFT24310.756ms, MTP216/295,296windows/1.73tokens per window/24.79ms per window.
Clean/traced full IDs and logical protocol match. This native slice does not run
AgentOps tools/tests and is not an end-to-end task-quality measurement.

Tracer adds12.94% to decode time; detached control differs0.045%. Decode has
complete bidirectional launch correlations. Prefill has615unmatched launch API
records, all in PP: coverage is partial, and no true GPU idle or complete PP
kernel budget is claimed. No HBM/PMC or measured occupancy claim.

Observed overlapping PP unions:BLAS11.00s, UDdirectMMQ8.09s, QSA5.68s;
DMA9.90s overlaps compute22.34s over24.44s. Do not sum these into removable time.
Decode owner unions2.76/3.53/3.39/4.65s indicate a heavier last owner with MTP;
they do not prove which dependency is the critical path. Next component work
must identify actual geometry/dispatch and measure E2E, not add inclusive waits.

## Long-context baseline and reproduction

The frozen R1 matrix uses unique canonical source context plus an original
AgentOps task, exact full prompts4/16/64/128/256K and caps256/512, cold KV and
unchanged reserves. It is running at this checkpoint. Natural EOS is retained;
a shorter answer does not qualify sustained256/512-token decode. A complementary
long coding workload will address this if the task naturally stops early.

Each packet directory contains immutable input.tar.gz, receipts.tar.gz where
complete, root analysis and transport receipts. copy-map.json maps curated files
back to their original A paths. Use safe regular-file-only extraction, python3 -B
and the pinned source/observer dependencies; replays run on NC without GPU.
The exact paths and all hashes are in the parent MANIFEST.json. Hardware runs
require a lease bound to the currently selected T1; do not invoke old I15 recovery.

HC root proof SHA7605748f95b0b01f51fcb7c29cf33b3581ddbff6006a795f4440178cc6a6c10e.
HTTP raw29c5283c7f7e7987ed4b0b154def39fc9bb5b897de95b7d11bc27e845f383590,6507383B/1187files; rootebbfb86ee70c72a5a66e903ee7ef94c4ea9d76bdcdd2e1bda63b85c6d47c76aa.
Longprofile rawd7928388e5e3575936cf72d87464d599b80b33771dfd9a16c731ddd76165b8fe,42337035B/138files; rootbdb1766339c222a8ea576b13f0d24ba238a888d031d44fcc8c29400e8ee9b9be.
Longmatrix inputaff597117a10249d640cd01bcd039f71160476dd26b68fe9fd95d68334a28a4e, rootreview70ff478af246413569808827ca882d5e1f7a02b7f45084da5202610a5763e418; frozen-v1 manifest enumeration bug preserved, v2 only excludes outer manifest.

Independent HC qualification replay8e89537d357b8ff3c1fd3c9b84b54320aabc0fd5c1205ea458cccf9d8ba54c90:4archives/1679raw files, all58HTTP/28298SSE/64native and state/semantic/root-proof objects exact; blockers0. Root release tooling sourced1bdee68f14eb269309712120a690789512fa5e6ead931928ef0ffc834f4eb0a and hostab32b74a confirm selected R1 recovery, full canonical tree,9libraries/N4 identity, noGPU CPU build, exact3HC env delta. Actual canonical build and deployment still pending; default feature OFF.


# Checkpoint — HC R2 selected; completed R1 cold matrix; continued long coding R&D

Canonical runtime982eaa89ca79150e99f795ac1055e745a0afe242/treea87a1155f6edef54111c5cbc2fea4d31647a6af1 was pushed to main.
Actual canonical build30.196324839s, ELF322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188, all9libraries and N4 identical to qualified isolatedv5.
Build receipt3b6c79ff2bc5e8265057d31482ac4866d567c9ef85b6f650c143cea41f6fcb51; source receipt0083b977763d22dc7015c56da8022735c0f2edab7945225c5a84ba79f6e73c29; canonical manifest35db72ba8ec85250b42a92c4a9f92564b471a1867ee145834e77917f08cc214d covers5533 files.
Root actual build readback7aeb176ee1581a70e7c05943357cde64dd59019a335b5c5d24d9098a5f38f925.
Actual deployment-readbacka9ab618e36a93bda33e31261cf44392c15b1722d434576eb95536b7a93995d90 independently checked selected mounts/args/env/binary/auth/status and both rollback chains. The immutable preparation receipts retain their original NOT_SELECTED statuses; the later deployed/live receipts establish selection.

Completed R1 matrix raw archivea9abf007886fb42fdbc5e45f0fa4c0dd20642af3aa2d7a055c5f9f952fa56dba,4,784,674B/300files, root analysis5810124bd613c9379cf7d46af1c4073ca878b17d06f707968a274f0587b14ce6.
12native/10measured/naturalQUIT0/job0/lease0, R1 recovery was confirmed before subsequent R2 promotion.
All full prompts/wire/native IDs/DONE/MTP/timestamps/resources/build/runtime independently replayed.
Boundary min free3191.3203125/3012.65625/3023.44140625/2943.78515625MiB are boundary observations, not peak memory.
All measured outputs stopped naturally at69–103tokens: cap256/512 is not evidence of sustained output. Retain the full256K PP range1121.81–1193.85; second PP time+6.42176975%, most slowdown in the latter chunks, no established cause.

C04 draftv1 source blocker was found before hardware use: generate.cpp root checkpoint still activates with ckpt0 when first turn>=2048. Blocked addendumb5c123f1b82dd34a3976deb353a35a3aa784faead36c7d0f23e8416e8ee50d6c.
Repairedv2 full source rendering rootaa027171a24b0ef6aada465adb9eb58ae382a0944cb297591247f2767585dce1 preserves original241token C04 task suffix and separates an intro134/135/136/136tokens at4/64/128/256K. No token slicing, repetitive filler, fake tool output or EOS suppression.
Its planned six measured64/128/256K ×256/512 requests remain diagnostic native coding outputs, not AgentOps tests-pass.

New R2 lease root review9ad0a7cdf290e8d96f2d33c2429bf0f3ef8551907b98b7fbb3af8035379d6101 binds actual deployed91b99160/qualificationf193551f/configc9a0c9e5/composeaa2f7e97/operator01b0dced.
Both automatic I15 and automatic previous-baseline fallback are false. Selection changes require a new explicit packet.
The next source audit evaluates existing MTP-on-GPU0 locality/lifetimes and memory accounting against actual last-owner load. No MTP candidate has yet been admitted or measured at this checkpoint.

## 2026-12-06 — копия пользовательского запроса продолжения R2

# GCNStrata — продолжение R&D / stock T1 R2 / UD Dynamic 3.1 / gfx906

Продолжаем незавершённую цель. Предыдущий агент остановился посреди реализации, не исчерпав перспективные гипотезы.

**Нужно продолжить разгон prefill и decode на текущем stock T1, используя наработки I15 и внешних доноров.**

T2 PARKED. Веса сохраняем текущие UD-Q3_K_XL Dynamic 3.1, HC194 BF16, INT8 KV. Никаких TigerGlass Q4_0, реквантов и снижения precision.

Ориентир 2000 PP / 100 TG, дальше прощупываем реальный потолок железа.

## 1. Восстанови контекст

Используй SSH nc-lab.

Рабочий репозиторий: `G=/home/opencode/ai/GCNStrata-ud-loopfast-20261204`

Артефакты предыдущих исследований: `A=/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203`

Главный документ цели: `$G/docs/goals/2026-12-03-ud-loopfast-t2.md`

Несмотря на старое имя файла, актуальная цель посвящена обычному T1.

Прочитай:

- Первые 25 строк цели, там актуальный production и результаты.
- Секцию `User scope override — UD Dynamic 3.1 stock T1 / I15 transplant`, около строки 3458.
- Последние секции начиная с `T1 R1 — HC short и новый expert profile`.
- Последние коммиты и git status.
- Pinned donor sources в цели.

Не надо перечитывать весь исторический T2 журнал на 6000 строк и заново исследовать всё, что уже исследовано. Доставай конкретные атомы контекста по мере необходимости.

Проверь live state на MI50 через существующий SSH маршрут nc-lab → amude.

## 2. Атом контекста — актуальный production

На момент передачи контекста, 6 декабря:

- Production: stock T1 HC R2.
- Runtime commit: `982eaa89ca79150e99f795ac1055e745a0afe242`
- ELF SHA256: `322c3e3c597d328f0bc63b1514c237d52793909243270e55f873e93eae685188`
- HEAD: `cf28e2d4`
- Working tree clean.
- Production healthy.
- R&D остановился около 04:51 UTC+3.

Release на MI50: `/home/radneon/strata/releases/gfx906-ud31-stock-t1-hc-r2-982eaa89-20261206`

Актуальная конфигурация:

- Original UD3.1, 48 слоёв, обычный T1, 4 owners.
- Native MTP W2, PW2/spec6.
- CPU role views ON, default CPU grouping.
- HC short/direct/T1 ON.
- INT8 KV resident 32768.
- Context 393216, рабочий 256K.
- Split 10/23/36.
- Resident experts 15944, по GPU 4271/4026/4098/3549.
- Owned PP4096, pipe0.
- Reserves 1600/2300.
- MTP_STAGE0=0.
- KNOWN_PP4=0.
- Coupled sampled PW2 выключен.

Не принимай snapshot на веру, проверь actual identity.

**Критически важно: новый recovery baseline уже R2, НЕ I15 T2 и НЕ R1.**

Актуальный lease kit: `$A/t1-selected-hc-lease-r2-v1/`

Manifest SHA256: `b64617dc25d1420e6312501527c8c57f600d089af379b355e13eeca50ad55430`

Lease pins SHA256: `2c0afd7213dc70db69b2b4be49685f399d707359474bf8f34d85b72b6d26d7c0`

Не запускай старые lease scripts, которые автоматически восстанавливают T2.

## 3. Атом контекста — измеренный performance

Первый stock T1 baseline на I15:

- PP64K 1142 t/s.
- PP128K 1201 t/s.
- PP256K 1195 t/s.
- TG 37–40 t/s.

После переноса CPU role views получили 56 t/s.

После восстановления обычного PW2 получили 85 t/s.

После HC short-prefill появился R2, уже qualified и deployed.

Фактические длинные coding benchmarks R2:

- 64K: PP1143, TG72–73.
- 128K: PP1200, TG72–73.
- 256K: PP1194, TG57–64.

Все шесть длинных measured requests действительно сгенерировали 256/512 output tokens, без ignore-EOS.

Прочитай свежий root analysis: `$A/t1-longcontext-coding-matrix-v2-root-analysis.json`

Архив: `$A/t1-longcontext-coding-matrix-v2-receipts.tar.gz`

Это уже полученный результат, не надо повторять baseline с нуля.

Исторический B3 T1 V8 на том же железе:

- PP64K 1795.
- PP256K 1902.
- PP384K 1887.
- HTTP PP до 1984.
- HTTP decode 84–96.
- Native greedy aggregate 108,67.

Исходные receipts: `/home/opencode/ai/strata-mi50-lain/artifacts/prod-bench-20261130/README.md`

V8 commit 2dcd45be является предком текущего runtime.

Это ориентир архитектурного потенциала нашего железа, не доказанная производительность текущего UD.

## 4. Атом контекста — где остановился предыдущий агент

**P1 — закончить MTP_STAGE0 и получить реальный аппаратный результат.**

Предыдущий агент уже написал candidate patch, CPU builder, провёл независимое source review и подготовил clean ABBA draft.

Не начинай это исследование с нуля.

На nc-lab прочитай:

- `$A/t1-mtp-stage0-runtime-v1.draft/source-receipt.json`
- `$A/t1-mtp-stage0-runtime-v1.draft/candidate.patch`
- `$A/t1_mtp_stage0_runtime_v1_src/build_v2.py`
- `$A/t1-mtp-stage0-builder-v2-independent-review.md`
- `$A/t1-mtp-stage0-candidate-builder-independent-review-v1.md`

Готовый ABBA draft:

- `$A/t1-mtp-stage0-native-abba-v1.draft/README_RU.md`
- `$A/t1-mtp-stage0-native-abba-v1.draft/binding-required.json`

Незавершённая binding реализация: `$A/t1_mtp_stage0_abba_binding_v1_src/`

Внутри: `binding_contract.py`, `hc_policy.py`, `host_check.py`, `runtime.py`.

Последнее изменение предыдущего агента было именно здесь.

Текущий статус: host admission prototype подготовлен и reviewed, actual candidate ещё не собран, ABBA draft UNBOUND, GPU gate не запускался.

Закончи builder/binding, проверь actual source/ELF и запускай аппаратный discriminator. Не обходи fail-closed admission, привяжи фактическую сборку и текущий R2 recovery.

Гипотеза: перенести native MTP drafter с GPU3 на GPU0, разгрузить наиболее тяжёлый последний owner, улучшить speculative overlap.

Сравниваем OFF/OFF и ON/ON флаги: `STRATA_MTP_STAGE0`, `STRATA_UD_T1_MTP_STAGE0`.

Same candidate ELF, ABBA, все остальные policies фиксированы.

Замеряй PP/TG, actual drafter device, stage timings, MTP acceptance, межкарточные transfers, CPU misses и новый memory ledger.

Перенос drafter может изменить resident placement, поэтому это numerical policy, не требовать искусственной bitwise equality между разными placement.

Если профита нет, выясни почему, сохрани receipts и переходи дальше. Не зацикливайся на MTP_STAGE0.

## 5. P2 — закончить KNOWN_PP4

Уже есть реальные результаты:

- Append32 PP1534,85 → 1252,15 ms.
- Полный request wall2469,65 → 2185,66 ms.
- 36 requests logical parity PASS.

Прочитай: `$A/t1-known-pp4-native-abba-v3-root-analysis.json`

Это не новая гипотеза, speed gate уже пройден.

Остались state/partial-STOP/drain/reset/remount/256K и AgentOps gates.

Перебазируй на актуальный R2 и при воспроизводимом профите закрепи в main и production.

Не расширяй область admission на произвольные размеры, пока не проверил исходный known-row механизм.

## 6. P3 — крупные архитектурные оптимизации QEngine

**Хватит бесконечно крутить мелкие guards и заниматься одним процентом на уровне отдельных kernels. Нужно переходить к уже согласованным архитектурным направлениям.**

После ближайших bounded экспериментов переходи к QEngine A/B/C. Они всё ещё не реализованы.

План GPS, можешь менять порядок по результатам реального профилирования.

### QEngine-A — Miss-only prefill staging + transfer coalescing

Донор QEngine 1.7.1, MIT, pinned commit: https://github.com/bpx03/QEngine/tree/e836bdde4a01b9ba957234b451ad4d9ba0a3a237

Исходник: https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/src/flash/flash.cu

`Worker::pfs_plan()`, строки 3961–4016. `FLASH_PF_STAGE_SKIP`, `FLASH_PF_STAGE_XMB`.

Прощупай actual prefill staging на T1, резидентные expert ranges, лишние copies, DMA fragmentation, объединение transfers и повторное использование staging ring.

У нас уже есть direct resident UD MMQ. Не реализуй второй раз существующий механизм.

Тебе нужно измерить реальные оставшиеся утечки, а не просто прочитать исходник QEngine и переписать его на HIP.

### QEngine-B — GDN projection-conv + prefill preparation fusion

`FLASH_DNCONVF`, строки 5514–5550. `FLASH_DNF`, строки 5383–5410.

На обычном T1 больше нет адаптеров Slider, поэтому механизм projection-conv epilogue и fusion chunk preparation проще, чем на T2.

Исследуй actual Q6_K/другие dense projections, causal convolution, Q/K norm, decay/beta, materialization и HBM round trips.

Сделай реальные component benchmarks, actual ISA, контроль FP32 accumulation/reduction order и whole-block measurements.

Не повторяй старый P16 tiny fusion с потолком 0,08–0,16% целого окна. Здесь другая гипотеза.

### QEngine-C — Dynamic VRAM aliasing

https://github.com/bpx03/QEngine/blob/e836bdde4a01b9ba957234b451ad4d9ba0a3a237/docs/advanced.md

`FLASH_PFB_ALIAS`, `FLASH_PFB_BIG`, `FLASH_PF_STAGE_XMB`, `FLASH_SS_LEND`.

Один из ключевых резервов большого prefill.

У нас owned PP8192 уже проиграл 4096, поскольку вытеснил expert cache:

- 16166 → 11790 slots.
- PP64K 1142 → 1059 t/s.

Просто увеличивать постоянно выделенный workspace бессмысленно.

Изучи phase-adaptive physical backing, HIP VMM, освобождение неиспользуемых capacity tails, safe aliasing между PP workspace и expert cache.

HIP VMM capability/pooled-storage/graph уже исследовали в предыдущем T2 цикле. Receipts и выводы есть в цели, не повторяй их с нуля.

Дополнительный source audit для T1: `$A/t1-memory-donors-source-audit-v1/`

Там уже выделено около 592 MiB потенциально устранимых requested allocations. Это ещё не доказанная физическая экономия T1.

Сначала actual memory ledger, затем prototype и hardware. Не трогай live KV, snapshot state, in-flight MTP, graph pointers и reserves.

При возможности использовать больший batch без постоянного вытеснения expert cache, исследуй его. Full residency не самоцель.

## 7. P4 — дальнейшие доноры и critical path

Изучи реальные профили текущего T1:

- `$A/t1-pw2-default-profile-v2-root-analysis.json`
- `$A/t1-longpp-agentops-profile-v1-root-analysis.json`

Известный реальный AgentOps workload 15635 input/512 output:

- PP644,13 t/s.
- TG69,79 t/s.
- MTP216/295.
- Window24,79 ms.

Наблюдаемые decode compute families: signedQ6, HC fused read, Q8, IQ3_XXS expert gate/up.

Long PP содержит значительные BLAS/MMQ/QSA/DMA расходы.

Не складывай overlapping kernel unions в предполагаемый wall gain. Старый PP trace имеет partial coverage, поэтому свежие эксперименты должны уточнять critical path.

Доноры:

**ATOM Mono / FlyDSL — whole-block persistent execution**

https://github.com/ROCm/ATOM/tree/6e752ba080f8b405b7a1ab3730e94090dcac9a48/atom/models/qwen38/mono

https://github.com/ROCm/FlyDSL/tree/547fbc2deb9e7274bf7a2408a64bff2dcc25bafe/kernels/monokernel

Task/stage scheduling, tagged dependencies, reuse intermediates, persistent CTA/owner execution.

Переносим архитектуру, не gfx950/MFMA инструкции на gfx906.

**NInfer — resident expert execution, speculation**

https://github.com/Neroued/ninfer/tree/09d8227db516e56cea0be3d770ed98cd2a6ebf9d

Не повторяй проигравший P17 decode протокол без новой проверяемой гипотезы.

**llama.cpp — few-row MMQ**

https://github.com/ggml-org/llama.cpp/pull/33584

Weight reuse, decode-once, activation reuse между verification rows. Native mixed UD/wave64, без FP8 conversion.

Проверяй actual shapes и instruction mix. Код донора это только треть дела.

Основной профит будет от твоих собственных низкоуровневых измерений, прототипов и понимания утечек текущей реализации.

## 8. Не повторять уже пройденное

- Новый T1 expert profile заменял 2231 resident pairs.
- Native C04 TG85,37 → 88,76, C01 TG84,33 → 86,56.
- Но AgentOps qualification не прошёл.
- Сохранён старый placement.

Root analysis: `$A/t1-profile-transplant-native-v2-root-analysis.json`

Не повторяй тот же профиль без нового механизма.

Pipe768 ускорял локальный prefill, но реальный AgentOps tests-pass оказался хуже на 8,64%, больше generated tokens. Production pipe0.

HC short/direct уже в R2, не надо снова его переносить.

Generic owned PP8192 отклонён.

T2 P17 miss-only decode, старые local P16 tiny fusions, GU21/IQ2/requant, W3 serial — отрицательные результаты сохранены.

Не считай negative result одного конкретного прототипа доказательством невозможности всей архитектуры.

## 9. Execution

Приступай к реализации, а не к написанию ещё одного плана.

План это езда по GPS, а не по рельсам. План мнём как глину (глиномес).

Используй текущую цель как карту гипотез, начинай с незавершённого P1, дальше свободно меняй приоритеты по actual results.

Работай автономно длинными циклами:

**Профилирование → гипотеза → временный прототип/бенчмарк → измерение → анализ → рефлексия → реализация → E2E → следующий эксперимент.**

Во время планирования проводи реальные низкоуровневые эксперименты, а не только source review.

Если детерминированно получен профит, квалифицируй, коммит и пуш в main, сборка production бинарника, rollout и actual readback.

Закрепляем результат и идём дальше.

После существенного изменения перепрофилируй бинарник, утечка может переместиться.

Не зацикливайся на одном направлении, не превращай каждую гипотезу в бесконечную цепочку подготовительных Python scripts.

Используй сабагента @general для независимого ревью, максимум один одновременно. Проверяй выводы самостоятельно.

Сохраняй raw receipts, failed experiments и причины отказов.

Не завершай работу только потому, что очередной prototype проиграл, или потому что новый R2 уже в production.

Цель ещё не достигнута, QEngine A/B/C впереди.

## 10. Квалификация и живой goal

Сохраняй качество, исходные веса, budgets, golden tests, INT8 KV и рабочий 256K.

Exact optimizations внутри фиксированного baseline проверяй соответствующими parity/state gates.

Numerical placement и scheduling policies проверяй по actual AgentOps и качеству, а не требованием побитового совпадения там, где оно неуместно.

Не маскируй failures. Не выдавай 25 semantic output tokens за sustained decode.

Не смешивай raw TG с временем до tests-pass.

Все GPU эксперименты через lease, проверка фактического idle, штатный STOP/drain/recovery. Автоматически восстанавливаем текущий qualified production R2 или его нового квалифицированного преемника.

Не останавливай пользовательские запросы ради эксперимента.

Делай копию этой подсказки в существующую цель: `docs/goals/2026-12-03-ud-loopfast-t2.md`

Документ цели это глина, её можно мять как угодно по ходу работ. В эту глину пиши успехи, неудачи, измерения, рефлексию и следующий выбранный эксперимент.

Продолжай исследование, пока остаются перспективные проверяемые гипотезы в активном scope.

В финале покажи реальные PP/TG по контекстам, AgentOps E2E, квалифицированный production, оставшиеся ограничения, неудачные подходы и воспроизводимые receipts.

**Начинай с actual R2 readback и незавершённого MTP_STAGE0 builder/binding. Заканчивай подготовку, запускай аппаратные измерения, дальше KNOWN_PP4 и переход к QEngine A/B/C. Не останавливайся на RECON.**

## R2 continuation — actual readback и возобновление builder

Root подтвердил actual R2: running engine322c3e3c, composeaa2f7e97, configc9a0c9e5,
healthy/loaded, in-flight+queued0 и единственный контейнерstrata-api.
HEADcf28e2d4, working tree былclean; исторические R1/I15 leases не запускались.
Подсказка выше сохранена с нормализованным Markdown, содержание scope сохранено.
Reviewed build_v2 материализован в`t1-mtp-stage0-runtime-v1`, manifest8f277c21,
input archiveab47bad5; actual CPU-only build запущенPID2361221.
Никакого performance или GPU qualification claim до аппаратного результата.

## T1 P1 — MTP_STAGE0 actual candidate и clean ABBA, 2026-12-06

**Решение: DO_NOT_PROMOTE_STAGE0.** Candidate собран из canonical R2 + исходный reviewed guard patch; не вводит новые kernels/precision. Все nine libraries и N4 object byte-identical R2, full5533source tree отличается только generate.cpp. CPU-only build93.64s, production before/after unchanged. Actual ELF `7980e68c2e3deff6facb2c50f8f982de7555f0f56d150f3ce0a9ccb371c6a45f`; root actual source/build readback `t1-mtp-stage0-runtime-v1-actual/root-readback.json`, SHAef5dac45109bd7f7ae7280a2be9f9d024ad372094b2d49d1829bb822fcf7115b.

Clean ABBA `t1-mtp-stage0-native-abba-v2`: C0,N1,N1,C0, same candidate ELF; меняются только STRATA_MTP_STAGE0/STRATA_UD_T1_MTP_STAGE0 OFF/OFF→ON/ON. 4freshprocesses×8requests, 32protocol requests replayed. Full input/output/finish/logical-prefix repeat exact внутри каждой placement; между placement bitwise gate не предъявлялся. Все measured512/256/128 outputs достигли caps; prime1 не считается decode speed. Job0/lease0, R2 actual recovery healthy/authenticated/unauth401.

Медианы OFF→ON:
- actual15635/cap512: PP806.308→803.935t/s, TG70.636→63.041t/s; TGms7248.7→8122.1 (+12.049%, paired+12.098/+12.000%), wall26645.36→27575.68ms (+3.49%). MTP216/295→210/301; CPU misses~11192→10413.
- C04cap512: PPms2018.50→1964.15, TG84.592→82.319; wall8072.28→8184.56ms (+1.39%); MTP235/276→233/279.
- C01cap256: PPms1742.30→1683.20, TG83.724→80.092; wall4800.44→4880.02ms (+1.66%).
- real tool append97/cap128: PPms1768.65→1724.95; TG81.567→80.499; wall−0.69%, но пары−1.64/+0.27% не дают воспроизводимого whole-request gain.
- afterC04cap512: PP−3.46%, TG85.187→82.681, wall+1.22%.

Resident slots OFF[4271,4026,4098,3549]→ON[4271,4026,4098,3926]. Освободившиеся377slots на последнем owner и снижение CPU misses не компенсировали ухудшение critical path. Не считать отрицательный placement proof невозможности всей overlap-архитектуры. Следующий ограниченный диагностический прогон измеряет stages, фактические peer/H2D bytes и memory ledger; затем P2 и QEngine, без бесконечной доводки MTP_STAGE0.

Raw archive `t1-mtp-stage0-native-abba-v2-receipts.tar.gz`, SHA177dab30b4dd45a1dfc15be35aacb7d87b6d24fad3a2efc1d4d4673be9a402be (181files). Root replay `t1-mtp-stage0-native-abba-v2-root-analysis.json`, SHA5d0ce63327fffcbccac3d0968955fd46ac7645a9d37a579fe4dbf6a987b782b4; reproduction `python3 -B $A/analyze_t1_mtp_stage0_abba_v2.py`. Первое root сравнение ledger остановилось только на JSON string keys vs Python integer keys; recursive check доказал единственное форматное отличие, normalization исправлен без изменения gate/данных. Failed initial receipt сохранён.

Observer v1 перед GPU запуском отклонён независимым review: c.out teardown race и nested HIP double counting подтверждены CPU ABI stub. V2 переносит c.out под mutex, ограничивает log outer HIP call, сохраняет explicit peer devices, защищает free map generation. Новые HIP get-device/mem-info вызовы и host logging означают diagnostic overhead; API latency не подменяет GPU DMA duration, allocation metadata не доказывает physical VRAM backing. V1 исходники/review/test receipts сохранены, fake compiled binaries очищены.


## T1 P1 diagnostic closure и KNOWN R2 state checkpoint — 2026-12-06

**MTP_STAGE0 остаётся OFF.** Clean same-ELF ABBA уже отверг ON: actual15635/512 TG70.636→63.041 (-10.75%), обе парные TG latency хуже примерно12%; numerical placement не сравнивался искусственно bitwise. Следующий ограниченный диагностический запуск завершён, P1 больше не удерживает очередь экспериментов.

`t1-mtp-stage0-diagnostic-profile-v2`: same7980candidate, freshC0/N1,16requests; clean same-placement inputs/outputs/logical state совпали. Job0/lease0, actual R2 recovery322c healthy/authsmoke/401. Raw archive145200803bytes/183files SHAea70928ada9f82369dea3b3f2e7f1d783b4330dbddde22d9fefd2d907f62969d. Root independent replay/census `t1-mtp-stage0-diagnostic-profile-v2-root-analysis.json` SHA50fa9db515fcfc7e0e90a7ea013c4783708d25251b8f511e0afea350f8faaeab.

Для emitted decode actual15635/512, OFF→ON, profiled и потому **не clean speed gate**:

- wall9435.192→10112.052ms; compute union8556.870→9192.986ms.
- Kernel unions owner0/1/2/3:3193.289/4115.870/3980.306/5034.180→4744.014/4079.891/4071.406/3350.624ms. Последний owner разгрузился, первый стал тяжелее.
- Два активных GPU7002.263→6318.935ms, один2173.927→3491.286ms. Это наблюдение overlap, не полный causal DAG и не сумма потенциальных gains.
- При ON directly observed300peer3→0 copies по81920bytes=24576000bytes в decode; OFF вместо них294localGPU3 copies=24084480bytes. Acceptance216/295→210/301; GPU reach wait8.86→11.24ms/window. Совместно с чистым отрицательным ABBA это объясняет, почему освобождение owner3 и377cache slots не дало TG gain.
- Decode launch/API coverage complete: zero launch APIs without kernels и zero kernels without API. PP partial:83OFF/47ON unmatched launch records. ROCprof DMA CSV не содержит decode copies, хотя outer HIP observer их видит; не заявляем полный bus/HBM coverage.
- Prefill actual15635:34528OFF expert-sized H2D calls, ровно4×(24576−15944); ON33020=4×(24576−16321). Шесть actual payload widths1510400/1971200/2176000/2380800/2662400/2867200. Native miss-only/resident direct MMQ уже работают. QEngine-A проверяет оставшуюся fragmentation/coalescing, а не повторяет resident skipping.

Allocation ledger observer v2 имеет zero unmatched/ambiguous allocations. OFF requested observed peaks GPU0/1/2/3=13363462456/13529323840/13513280704/13596756792bytes. READY sysfs physical snapshots=13733412864/13920120832/13915852800/13988605952bytes; не peak. На каждом owner actual33554688byte GEMMworkspace request и976905472byte PPgroup request. Foreign PLE27852800byte allocations наблюдаются на1/2/3; RoPE96MiB является arena carve, поэтому отдельный allocation counter его не показывает. Эти данные не доказывают physical reclaim и не дают права трогать liveKV/snapshots/MTP/graph pointers/reserves.

Неудачи сбора/анализа сохранены: generic collector200MB/filelimit отказался на328MBtrace, создал только partial archive; новый exact-run collector проверил183files/1.139GB uncompressed и400MB/filebound. Первая root concurrency assertion не учитывала отсутствующие в drain tail owners: исправлен четырёх-owner набор с empty intervals, точное равенство вычисленных значений сохранено; failure log retained.

**KNOWN_PP4 R2 state v2:** main58requests completed, matched27noncancel exact, rawdifferences0, committed owners/active QSA/GDN/PLE/logical prefix/MTP acceptance/physical boundaries PASS, both256K completed. Partial control10requests completed, затем observer literal `conversation cache: restored 6749 tokens` assertion FAIL; preceding actual resume6749/read95/chunk90 guards passed. ON partial timers не запускались. OriginalFAIL/job1/lease1 preserved, R2 actual recovery healthy. Следующий gate отдельный partial-only; main58 и256K не повторяем. CleanR2 ABBA36requests/8engines frozen as`t1-known-pp4-r2-abba-v1`, manifest8098514606bc021d341c25a2ef6e3d43984b2867ce340261f94fbdae0bd8d812, inputSHA6be63fc218379feeb6405d69e12122cc29fa59da1727e389ab6b68c2175062fd; onlyKNOWN delta,HC ON,oldplacement,R2recovery.

QEngine-A component prepared for all4GPUs, actualsix widths, groups2/4/8, outerguard/rowtail/fullpayload parity; compare ordinarycopies vs pitched2Dcoalescing, no modelperf claim. QEngine-B source prototype complete: Q6 projection128-channel ownership +causalconv/QKnorm epilogue, original R2 references/weights, W1/W2, component and wholeGDN scopes, actualISA +FP32 strictparity before timing. CPU builders bind actualELF/source; GPU gated separately. No production promotion at this checkpoint.


## T1 QEngine A/B hardware и KNOWN partial-STOP closure — 2026-12-06

Root replay: `t1-qengine-ab-components-v1-root-analysis.json`, SHA256 `7fb6691d49afa2fa9d78d1915fc7e8becdede7fb3a7eca25738679286d41c725`. Both component packets completed job0/lease0, checked actual selected R2 recovery. These are isolated component measurements, not inferred PP/TG or AgentOps gains.

**A, remaining transfer coalescing.** `t1-qengine-a-transfer-component-v1`, actual ELF `da0b1bd1d6d644886e688c5f291860ff19702619b0150ad648d0ab83a4896dbe`; raw archive SHA256 `663875fd240ab9771f24c4515b0adc605554de29c9410d1507b400da838540e9`. The six observed UD transfer widths, four gfx906 owners, groups2/4/8 and three ABBA cycles produced864samples; exact payload, entire ring, row tails and guards PASS. Both arms use the same pinned host slab and owned pitched ring: grouped ordinary copies versus one pitched HIP copy. Median GPU-span latency changes: group2 −0.8466%, group4 −1.1674%, group8 −1.7125%; host submission time changes −20.77%, −56.22%, −76.02%. The measured copy span includes submission gaps. Actual runtime grouping/waiting and overlap are not measured. Current PP already excludes resident/peer-resident experts; no duplicate miss-only implementation. Decision: do not promote a production coalescer on this small isolated gain; retain evidence, keep broader staging/scheduling mechanisms open.

**B, original Q6_K projection plus conv/SILU/QK normalization.** `t1-qengine-b-projection-conv-component-v1`, actual ELF `81724b55de8033b4a4f20c503f26829d6e47ff1440569d85c7f134f7637385c9`; raw SHA256 `9823c44cb1241291faed8b2facb582c4f5ede778b7c59e490e55323c44edfaec`. Actual original L16/L38 weights,16 strict parity cases across W1/W2 and4 patterns; exact FP32 full-word intermediate/output/state/quantized-output parity, guards and changed-input graph replay PASS. The broad R32-per-wave prototype loses: whole-GDN captured graph64visits W1 9.9124→17.7470ms (+79.0653%), W2 11.0775→17.9055ms (+61.7229%). Projection-only replacement is also slow (+81.36%/+62.36%). Actual native machine code is byte-identical to canonical; custom no spills, but allocatedVGPR W1 72/76, W2 108/112 and register-only occupancy ceilings3/2waves perSIMD versus native9/5. These are occupancy bounds, not measured hardware occupancy. Whole-block scope includes input quantization, QKV, conv, AB/Z, recurrence, output quantization/projection; HC/residual/MoE excluded. Reject this geometry, not projection-conv fusion architecture. A narrower rows-per-wave geometry or long-PP materialization fusion needs its own measured hypothesis.

**KNOWN_PP4 remaining partial STOP gate completed.** `t1-known-pp4-r2-partial-v3` actual run `mtp-serve-run-20261206-185617`, job0/lease0. Raw215files SHA256 `1d82381fda107fe4a970dfba61742ee341a227b4263ef9809ceb14ef964d674a`; independent root protocol/state replay `t1-known-pp4-r2-partial-v3-root-analysis.json` SHA256 `d3ccce6f412a0dcf95354103abed72e486fb3a4504417bdb174e1850ac869cf1`.40requests/4freshprocesses; control then three pre-registered STOP timings0.25/0.75/1.5s. All three interrupted inside known segment[6775,6839), committed reaches6793/6805/6823 with3/4/4 outstanding windows. STOP write→DONE472.71/505.44/563.27ms. Successful drain is source-proven from the existing witness after checked four-owner/MTP synchronization, not invented per-stream timestamps. All27 compared non-cancel follow-ups have exact committed target state and logical results, including edited retry from active checkpoint6749, live continuation, parked remount and reset. Raw stale/MTP hashes differ and are preserved; no raw-MTP bitwise claim. The earlier v2 observer failure remains FAIL in its original receipts. Main58 and64K/256K already passed in v2 and were not repeated here.

Next active actions: unchanged clean36 known32/control97 ABBA on R2, then actual AgentOps qualification; QEngine-C candidate source and isolated CPU build for disposable PP KV staging physical backing. C source has only prefill.cpp plus a new internal header, fixed virtual addresses and checked phase drains. It leaves SessionKV, snapshots, in-flight MTP and graph pools untouched. Source review corrected presence-based STRATA_KV_STAGE_OWN admission before build. Potential404MiB/owner backing retirement is an unmeasured hypothesis until actual hardware ledger and same-placement/state gates pass. Production remains qualified HC R2, KNOWN_PP4 OFF and MTP_STAGE0 OFF.


## T1 KNOWN R2 clean closure и C physical backing FAIL — 2026-12-06

**KNOWN clean R2.** Run `mtp-serve-run-20261206-190601`, job0/lease0, raw257files SHA256 `75fde4a58d94d92c263aa6f6c2a25d5cd074e411825858ac47419a0d689e77b9`. Root `t1-known-pp4-r2-abba-v1-root-analysis.json` SHA256 `a9fd515479a57a483f6181f1900ce58573c701d18467b279d0884d402b472ed1`; independent raw review `c144d3b3d58d528f2e932b176dfca0d67d19f52d15ba9c5749500b5a4f2be5a4`.36requests/8freshengines, full inputs/outputs/finish/MTP/prefix/PPpartitions exact. Original v3 fixture, onlyKNOWN flag, HC ON/defaultCPU2/old15944placement. Positive32 PP1511.90→1264.35ms, paired−17.243%/−15.500%; request wall2441.870→2196.864ms, paired−10.643%/−9.422%. All append32 requests produced68tokens and naturalEOS; no ignoreEOS, not a256/512sustaineddecode result. Prime6812 also contains a known62row segment and PP15283.3→14776.4ms. Negative97 PP1699.45→1715.05ms/wall3264.56→3274.17ms; noKNOWNdispatch.21asyncphysicalcounter differences preserved. Earlier main58/64K/256K and partial40 remain the state proofs; no redundant long baseline run.

Actual frozen AgentOps packet `t1-known-pp4-r2-agentops-v1` manifest `0e30e20cd869cd86c2f95001c52e4e2192c2697ea55434a70b388d9501423ee0`, input `1e721962be7a60db5d0db3cdd3bdfef1890de3e60de2296e1c718ac0115087a3`. Same two heldout tasks,12turns/4096tokens/900s task budget and original goldens. OnlyKNOWN OFF/ON; raw native/app/logical oracle unchanged. Offline existing end-marker parser records eligible known segment counts/ranges, including zero; it adds no positive-hit or performance gate. Native/state proofs explicitly bound, old main-v2 observer failure preserved. Actual GPU launch started after C recovery and the CPU-only B build completed. Result pending; no promotion yet.

**C actual build and memory discriminator.** Source only prefill.cpp plus `t1_pp_stage_backing.hpp`, actualcandidate ELF `927af2df74d3e69beaeef449d13737f1bd0b588761903f68c12bddb2d985cf80`. CPU build45.31s;5534sourcepaths rehashed, onlyprefill.cpp.o differs; all4GPUobjects and other8libraries exactly R2. Root actual build `dcd64f3617b048f297edfdb47bb2009fb8e8cee0a2bda499fff1e3c2994eb4a9`. Clean samecandidate C0/N1/N1/C0 run `mtp-serve-run-20261206-191558` completed32requests, then exact-output FAIL (job1/lease1); actual R2 recovery healthy/auth401. Raw174files archive `102304f7e6f204001a0db695b9ad6c5295b6cdcaa8f8a219fae867aa0dd383f9`; root `t1-qengine-c-stage-native-v1-root-analysis.json` SHA256 `4b2a284e508e50f29c090130cc2f4e94850d75bf541e6204f1b126f55ab5f4a4`.

Both ON arms actually charged423624704bytes=404MiB perowner atstartup and retired all mapped PP backing after everyphase. Each hipMemGetInfo retirement delta equalled its mapped bytes. All owner virtual addresses remained fixed throughout eachprocess. External sysfs afterrequest differences were400.230–405.914MiB/owner; total nominal retired staging1.578125GiB across4GPUs. Slots remained[4271,4026,4098,3549], old profile/source unchanged. These observations establish physical reclaim for disposable staging, not expert-residency-ID equality, peak memory or automatic throughput gain.

**C correctness failure is real and retained.** First ON arm `01-N1` coldactual15635/cap512 matched first2tokens then chose1510 instead of279 atzero-basedindex2;506of512positions differ. Second ON and last OFF exactly match first OFF on all8requests, and everyother23cross-armrequest comparison isexact. Cause unknown: source/ownership defect versus sensitivity of existing asynchronous accumulation/order must be discriminated. No state or AgentOps qualification and no promotion. PP15635 was about19379.15→19365.85ms, but the divergent trajectory is not a matched decode comparison; no speed gain claimed. ShortPP timing varies acrossarms and is not a qualified result.

Next C action is bounded sameELF fixed15635/teacherforcedprefix0/1/2 committed-state observation, preserving cleanFAIL. Existing STRATA_DUMP_FIRST_LOGITS source hook is serial-only (`while !pl_ran`); ordinary PW2 will not emit those files. Do not call missing files first-logit evidence or silently switchPW2. A future PW2 observation hook requires separate source/ELF binding.23-case state/STOP/reset/remount/64K/256K draft remains blocked for qualification until the failure is understood. Only after actual memory/state safety can largerphasebatch or cache reinvestment be evaluated; reserves/liveKV/snapshots/MTP/graphstorage stay protected.

**B bounded followup built, not measured yet.** Only geometryR32/256threads→R8/1024threads changed; exact originalFP32Kloop/XORreduction and80heads/128outputs retained, samebench/fixtures/wholeGDN/graph/canaryschedule. Actual ELF `a62815b3075c20eee713ab89019fa21655eacc5e8f0886e8fd42af58dd793cd2`, ISAaudit `fee8809ee0c050f6fa406147ad6cde8d6d22c6c248ee7933398971cd341fdb21`, finalpacket `t1-qengine-b-projection-conv-r8-component-v2`, manifest `49529ec79e0a18cd7c931b4e2be78f8058aece6cd9ae6f793c75639e1e70392b`. CPU build and actual binding complete; hardware parity/performance pending. This tests the measured high-register geometry loss, not an open-ended percent-level retuning loop.


## T1 B R8 hardware negative и AgentOps source-admission correction — 2026-12-06

**B R8/1024 завершён на actual gfx906.** Component ELF`a62815b3075c20eee713ab89019fa21655eacc5e8f0886e8fd42af58dd793cd2`, manifest`49529ec79e0a18cd7c931b4e2be78f8058aece6cd9ae6f793c75639e1e70392b`, actual ISA`fee8809ee0c050f6fa406147ad6cde8d6d22c6c248ee7933398971cd341fdb21`. No spills; allocatedVGPR W1projection/fused48/52, W2 60/64 вместоR32 72/76 и108/112. Canonical W1/W2 native reference machine-code exact; math/fixtures/bench unchanged. Sixteen full-word FP32/state/guards/commit0..T/changed-input graph cases PASS;144samples ABBA/ACCA,12captures,64visits/sample. Whole-GDN graph W1 9.964316→12.058955ms (+21.6716%), W2 11.066875→12.597596ms (+13.8258%); projection-only также хуже (+16.21/+14.83%). Lower register pressure помогла относительно прежнего неудачного geometry, но native throughput не восстановила. Не продвигать, дальнейший перебор той же ownership family остановлен. Это не опровержение large-prefill preparation fusion или другого persistent execution механизма. HC/residual/MoE и actual model PP/TG в component scope не входят.

Run`mtp-serve-run-20261206-193605`, job0/lease0, natural cleanup и selectedR2 recovery PASS. Raw`$A/t1-qengine-b-projection-conv-r8-component-v2-receipts.tar.gz` SHA`128e67fa4287b4a73fcbebd59547419aea80f8bec059e93fee183f4ab6df0c52`,132files/5920219bytes. Root replay`analyze_t1_qengine_b_r8_v2.py`; root` t1-qengine-b-r8-v2-root-analysis.json` SHA`3f188fd32456a0c404475418a31101bd129f7ea0f49115e9772d14edd1dcaeb2`.

**KNOWN R2 AgentOps v1 — harness FAIL до inference.** Frozen package был actual-bound к R2, но `preflight.py:78` сравнил все POSIX bits с canonical Git100644. Actual source имеет603неисполняемых0664files; это правильный Git100644, content/path identity не опровергнута. Driver completed=[],0tasks. Ни PP/TG, ни AgentOps correctness этим запуском не измерены. No chmod/canonical mutation. Новаяv2 использует byte-exact pinned`release_contract.verify_filesystem_tree`: fullpaths/implicitdirs/lstat type/size/SHA/symlinks/Git executable class. Read-only actual verifier уже прошёл5533files/705dirs/283587992bytes; полный inventory сохраняет POSIX0644=4879,0664=603,0755=51. Tasks/budgets/goldens/semantic probes и existing KNOWN gates не меняются.

Run`mtp-serve-run-20261206-192831`, original job1/lease1 и failure сохранены, selectedR2 recovery healthy/auth PASS. Raw`$A/t1-known-pp4-r2-agentops-v1-receipts.tar.gz` SHA`d1f96e09a0034f9e1bdca29dc8d28aa8d9499aafc808b9b7aa36fe367128b7dd`,326files. Root` t1-known-pp4-r2-agentops-v1-root-analysis.json` SHA`8357d7ef0caa2c1ed9f25a629279c0c79039ec108825aea34d37cfdefa12b3e2`. No qualification/promotion. Source preflight repair идёт параллельно C fixed-prefix state discriminator; original C exact-output failure не пересматривается.

Git SSH fetch получил publickey отказ; read-only HTTPS fetch успешен, GitHub connector подтвердил push permission и actual main`cf28e2d4fee455eb72ddc2093a7b59a4c4d3ba2f`. Этот transport failure не мешает R&D; root использует доступный authenticated connector для будущей фиксации. Production остаётсяR2/KNOWN0/STAGE0off.


## T1 KNOWN R2 — завершённая bounded qualification и подготовка R3 — 2026-12-06

Actual AgentOps v2 run `mtp-serve-run-20261206-194031` завершился job0/lease0, R2 healthy/idle/authenticated восстановлен. Root replay rehashed978archive files и320frozen files; actual source/tree/ELF,42native legs, full input/output IDs/finish/MTP/prefix/PP, tool feedback и последующие HTTP inputs, normalized/raw histories, final worktrees и usage сверены. Source-admission v1 FAIL до заданий сохранён; POSIX0664 противGit100644 исправлено использованием исходного canonical executable-class verifier, без chmod исходников. Отдельная staging-prefix ошибка v2 произошла до lease/GPU, её correction receipt сохранён; frozen bytes не менялись.

OFF/ON AgentOps: два задания SAVE12turns15tools и logit7turns8tools;13/12 golden tests,0tool-argument errors. Время до tests-pass264.563048856→261.438545123s, наблюдаемые−1.181%. Обе ветки имеют0KNOWN dispatch: attribution кKNOWN запрещён. Native aggregate после начальногоcap1warmup:20legs,30289new prompt tokens,10104native outputs, accepted/offered4382/5707 в обоих arms; PP283.775→285.360,TG72.359→73.662. Это mixed AgentOps workload, не long-context coldPP и не доказательство ускоренияKNOWN.

Root и независимый replay исходных semantic probes: logit21/29,SAVE16/16, outcomes byteexact. Восемь прежних logit failures (outer-shape/cache identity, unhashable validation, signed zero transport) сохранены. Qualification ограничена отсутствием регрессии на frozen workload, не универсальным качеством модели.

Production decision: включить только `STRATA_KNOWN_PP4=1`, исходный admission7..64, verifierwidth6/credit4. Ядра/precision/placement/CPUgrouping/HC/MTP/reserves/ownedPP/pipe остаются R2. main58/state/64K/256K + partial40/три реальныеSTOP/drain/retry/remount/reset + clean36ABBA + AgentOps/semantic gates завершены. Append32PP1511.90→1264.35ms(−16.373%),wall2441.870→2196.864ms(−10.034%), обе пары положительные;68naturalEOSoutputs не выдаются заsustaineddecode. Newmain canonical configure/build должен дать те же9libraries/N4/actualELF. Immutable release и actual selection ещё впереди. Recovery до успешного readback — строгоR2; после него нужен новый selectedR3leasekit.

Receipts в `/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203`:
- `t1-known-pp4-r2-agentops-v2-receipts.tar.gz` SHA`b475beb2fcd79628e34f04d911af5f9f596ac11ddc680dc9db3c193600cffb44`.
- `t1-known-pp4-r2-agentops-v2-root-analysis.json` SHA`85aaf92ff37ade977e7b5e994f4fdeb1c49c7660f7b101c35bff6fda605f4924`.
- `t1-known-pp4-r2-agentops-v2-semantic-root-replay.json` SHA`31e2c31fb6ea20afc318b155c2764437b7e7c01874d32c37618e2429b23153a9`.
- `t1-known-pp4-r2-agentops-v2-independent-qualification-review-v1.json` SHA`f92a731d88017d947faa7efe03d8e5c1da9189ee464f5fc1728c057d38ea2296`.
- `t1-known-pp4-r2-qualification-v1.json` SHA`ccd65704ef446979a86944fae728dbbb32b1a09b211eb0eba4de54b9ff3903c2`.

QEngineC diagnostic отдельно: final packet `t1-qengine-c-stage-prefix-diagnostic-v1`, manifest9c8d6348457601fd93835488f57f5c35b2ef775365bf0aeaa638419daca82def, input0a7103d2ce6ce05c7efd19521ebb3455567a2f99446796bfea631c68450ab574. Тот жеcandidateELF927af2df;28requestsC0N1N1C0, исходный15635/cap512 иcap1/2/3 сcheckpoint0 для сравнения границ committed state. Это bounded-cap diagnostic, неteacherforcing. State observer может скрыть первоначальную гонку; PASS этого опыта не переклассифицирует original clean outputFAIL. Source retirement audit не подтвердил prematureunmap: HC T1 drainjoinallfutures/checkallstreams выполняется до возврата; ignoredbool — локальная слабость ошибок, причинаcap512divergence не установлена.


## T1 QEngine C — bounded-cap diagnostic: exact prefixes, затем nonfinite reset — 2026-12-06

Actual run `mtp-serve-run-20261206-195832`, job1/lease1. C0 завершил7requests, N1 завершил6; наreset-C04-256 engine выдал `DONE 0 241 1599.8 35.7 nonfinite`,non-finite logits вposition240,row0 (`#879` — literalномерhistoricalguard/issue, количествоNaN/Inf не измерено), ни одногоTtoken. Parser fail-closed сохранил failure. Последние2armsне запускались. Это actualenginefailure, не простоошибкаobserver. Предыдущие6requests (warmI06/C04,cold15635cap512,prefixcaps1/2/3) совпалиOFF/ON полностью: outputIDs/logical/committed/rawstates,0differences. PrefixL15635/36/37 exact не разрешаетpromotion и не стираетпервоначальныйclean cap512 divergence.

Все7ONprefillphases каждогоowner физическиretired: mapped_after0 иfree_after−free_before=mapped_before,stableVA. Rootcause после повторногоPP/reset пока не установлен. СледующийCэксперимент должен локализовать lifetime/backing/dataownership, не менятьprecisionилиgoldens. Cне входитвKNOWNR3.

ArchiveSHA`6c9bf4c22208f9db2d06471a2401749938cbb8eac4ca2b05fc894a809635c209` (240files,3105936B). Rootanalysis`c18efb6bd46b023f98f66b7e10604500b5c767c5b7e1e7b83c5bcb733c29e726`. R2recoveryidentity`0b1cef258df0a1739d30da4a0c02882fd98f8393b028d9e77a173a138e0880ff`,PID2492372, healthy/idle/authenticated,exactR2ELF/compose/config/slots.


## T1 KNOWN R3 — published canonical build, qualified production и новый recovery — 2026-12-06

Checkpoint `d3d6d78cf139495a93c4ebeeaf8a603375d0d8ae` опубликован в main, parentcf28e2d4, tree1dff48419e21ddfb47adc59d82db378e6fd5c20b. GitHub actual ref и fresh HTTPS fetch подтверждены; другой local-main worktree на d160cf8f не менялся. Runtime/build code exact R2: новый main содержит goal/receipts qualification. Из полного canonical archive выполнены настоящий CMake configure/build -j2 (CPU16–17/8GiB/networknone/nodevices), source filesystem проверен целиком, все9static libraries/N4/ELF byteexact R2. Root actual readbackSHA66b5a472ffded13a5bb0786644ca99d64c55271216d70bdec87dd5bd9c847dad; build receipt5e980172cce50cb7f8e152c949bacdaec772eb6d2b7118dd29b7059fbdb7f61f; canonical source manifest8969ce292e3683099f334ad55c2bb3c1ba7adc72442cc1a46598dfab7a751e2e.

Actual immutable R3 release/config/compose prepared with R2 before/after identity exact. Idle STOP/drain accepted, no user requests interrupted, R3 start + authenticated alias/sampled/reasoning/count_tokens HTTP smoke passed. deploy.exit0. Independent root live readbackSHAc40613567bf474a4425481e15511b0901f481a953ee6cfc272cdff7c051394bc equals both before/after smoke identities: PID2524127, exact ELF/native args/controlled environment/readonly mounts, original15944expert slots, HC ON, KNOWN1, healthy/idle/authenticated/unauth401. Qualification7224c71b0b950fd77a714e96f8270e7214db9773f2c9c636aa73121c78aa6fcf; deployment9009795e3803786dc381f7534e7e861135a614b07a3f06e48386827726e0b43d.

Bound selectedR3 lease kit manifest81dc58bdb48f153f4e4666b1f965c95593866afc7d3b2a206e5d645b94e5ac67, pins19e0c383b0e511cf64d9b6e3e0c7eabe9374cae11416909042f060b3fadfba81, helper6c9a5b4dcb12df29d72a57a168eb090d4d3a3bc619f42761c7d67691f5558604. Source review verified9unchanged transport/safety functions and byteexact R2 shell transports; selected binding now requires actualR3 deployment/qualification/config/compose/smoke/freshidentity. Automatic fallback to R2/R1/I15 forbidden inside new experiments. Root source review3b0878441bc6553718a96dcc11a18a4986fbde39fc870b293ec540b75fb76fb4.

Bounded KNOWN performance and scope unchanged: append32PP1511.90→1264.35ms, wall2441.87→2196.86ms;36clean requests exact,58main state +40partialSTOP/drain/retry/remount/reset +AgentOps/semantic gates. NaturalEOS68 is not sustained decode. AgentOps tests-pass264.563049→261.438545s,19turns23tools/full histories/native IDs exact,0KNOWNhitsboth: no mechanism-specific AgentOps speed claim. Logit21/29,SAVE16/16 unchanged; old8logit defects remain. No admission expansion, no positiveKNOWN256K speed claim, no new long-context matrix. Target2000PP/100TG not reached.

Transport failures retained: source transfer240s timeout occurred before remote packet/source/build creation; actualR2 healthy/idle reverified, full archive repeated with1500s deadline. After complete hash-checked transfer, nested launcher newline SyntaxError occurred before compiler. Corrected chr(10) wrapper first hit strict frozen admission because its own recovery receipt was inside packet. Receipt moved outside immutable inputs; exact builder.frozen replay and freshR2 identity passed, original frozen builder/source untouched; actual CPU build then passed. These are harness failures, not runtime failures. Rawlogs2322c60d… and166e728b…; failed admission log/raw receipt included in canonical archive. No safety gate weakened.

Reproducible receipts under A:

- `t1-known-r3-canonical-d3d6d78cf139-v1-receipts.tar.gz` SHA82dd3d013b7cb4be0a66f7c6e62c9f361e4ec0ac4b785d350e933796db3ce147.
- `t1-known-r3-production-prepare-receipts.tar.gz` SHAc29a8ffc034debd31d04c6a22c18752823a17d0d882443e3f6d4bc31ee6bb810.
- `t1-known-r3-production-promote-receipts.tar.gz` SHAed4289c02b9bc170d6686157f7ec5b03e7c62f9dff2840de9f213caa7a8b690a.
- `t1-known-r3-selected-root-readback-v1.json`, `t1-selected-known-lease-r3-v1/lease-inputs.json`.

## T1 QEngine C — held-backing boundary discriminator v2, actual R3 recovery — 2026-12-06

Original clean outputFAIL and subsequent reset nonfiniteFAIL remain unqualified. Corrected old diagnostic root is `t1-qengine-c-stage-prefix-diagnostic-v1-root-analysis-v2.json`, SHAcfaeec42b099d0c47f12c296c4ba96fdd8e5493f2ff52a475d5ab93ec7c96461. Earlier c18efb6b analysis is superseded only for erroneous interpretation of literal `#879`: it is an issue/guard marker, actual nonfinite count was unknown.

New temporary candidate patch1d91e1a05286e4316a5d1ac96c3499c35c1dbfd1663fd66353d9eba35fa218a4, prefilld66fcca38a239e544810fb0e84f38dab8dfda77bbd75c634fda1199588cdc7e6, header512b82d6fa0dfb50f8ce9d1c3e4bcbc04dad434d2137b8d2003d50e04e872cf5. Both arms BACKING1; C0HOLD1 retains full404MiB/owner untildestroy, N1HOLD0 repeats original dynamic unmap/release/create/map. Both zero same rounded active prefix in same stream/order; PP240active8MiB/owner. Checked final chain drain strengthened; ignored bool is not an established root cause.

Optional identical WITNESS1 observes only completed rootPP pos0=0,n240 after checked chain drain, immediately before/after retirement: fullcommittedGDN/PLE/host-authoritativeKV[0,240) hashes and lastprefillFP32residual row hash/rawexponent nonfinite count. No firstlogits/MTP/nativeR/indexer observation; hashes weaker than byteoracle; readback changes timing. This is diagnostic, not speed qualification. Held backing is not memory savings. Held PASS/dynamic FAIL would implicate lifetime/remapping/capacity/allocator behavior, not by itself prove a ROCm defect.

Root source review0b47eb1e0cb32f084b7105be1e507db9e550922f23cfa934b0f9222562d8a6d8 independently replayed two-file patch from exact R2. CPU packet `t1-qengine-c-hold-backing-runtime-v2`, manifestbe73caf13f525297ea10b4f27b21f2c7c3932855cd991850b4197a7ebd121348, input9cde331638065478d2577dcebe8e52e48aef64102f695745c1673eddc58be967, newactualR3recovery; sourcebaseR2 is not recovery baseline. CPU build launched; actual ELF/fourGPUobjects/eightotherlibs/fullsource parity still required before hardware. Next bounded ABBA C0/N1/N1/C0 keeps original7requests,15635cap512/cap1/2/3 and resetC04, PW2/KNOWN0; no further native requests after a native fault. After candidate actual hardware result, continue architectural work rather than promote diagnostic-only evidence.


## T1 QEngine C2 — actual held/dynamic VMM: owner1 nonfinite до retirement — 2026-12-06

CPU build `t1-qengine-c-hold-backing-runtime-v2` завершён: actual ELF `cfa4d074710c4ecf1c40bdf04f0a6fb70b6d82ec75731aa49cd05f40c68eca46`, prefill library `5dcdb28d42d4c8883c636a75d51cf2aa6c7ae40211bc6d462c2d68e0102bf76f`. Только prefill.cpp.o изменился; остальные8libraries и4prefill GPUobjects, включая HC N4, byteexact R2. Full5534file source parity и fresh selectedR3 identity PASS. Buildreceipt43ec45a6c8e7e6df02d433280abae5eab12aa92929f0723953d211f99542ad0f; rootactual8f6b99f2fb2cb4481dac8b19671735c41bebf91c8c9e4d97f294a95d36cea1f1; CPU rawarchiveb221eb6e06635b2707377ed8abcfbc21bc1ff84bb0606986813ae82314835919.

Hardware packet `t1-qengine-c-hold-diagnostic-v2`, manifest1fcccd97d1ba6c105ea871e3e5240d8620a4aab977d161f01f158a175875907b, run `mtp-serve-run-20261206-213755`, job1/lease1. C0HOLD1 прошёл7requests, N1HOLD0 прошёл6 и остановился наreset-C04: `DONE 0 241 2036.2 39.8 nonfinite`,0outputs,firstnativewindowposition240,row0. Остальные2arms не запущены. First6 input/outputIDs/logical/committed/rawstates exact, включая15635/cap512 иcaps1/2/3. Это реальный runtime failure; fail-closed protocol сохранил его, не переименовал в observer error.

PP240 boundary witness: warm-C04 обеих веток и held reset finite и hash-equal для всех4owners. Dynamic reset owner0 residual/GDN/PLE/host-authoritativeKV hashes match held; owner1(layers10:23),owner2,owner3 уже имеют10240/10240nonfinite residual elements BEFORE retirement. Их GDN/KV hashes отличаются; PLE unchanged. Все наблюдаемые before/after-retirement hashes unchanged. Следовательно, первый измеренный испорченный owner boundary —1, повреждение уже есть внутри завершённого PP до текущего unmap. Precise kernel/layer и первопричина неизвестны; предыдущие mapping phases, capacity/address behavior или collateral state damage не исключены. Это не доказательство ROCm defect. Witness observes только последнююPPresidualrow239, полные committedGDN/PLE/validKV hashes, не nativeR/MTP/indexer/firstlogits; hashes не raw-byteoracle, readback меняет timing. Literal#879 не количество NaN/Inf; измеренный10240count относится только к residual.

Memory ledger: startup фактически charged423624704B(404MiB)/owner у обоих arms; held держит до destroy. Dynamic7phases/owner: rows6144,240,15636×4,240; active12/8/20/8MiB соответственно, после каждого checkeddrain mapped0 и measured free delta равен retired bytes. StableVMMVA, original15944expert slots, но fullresidentIDhash не измерен. Это boundary measurement, не continuouspeak; никакого speed/quality gain не заявляется. Original clean512 divergence и предыдущий resetFAIL остаются открытыми.

R3 recovery actual: PID2539964, commitd3d6d78cf139495a93c4ebeeaf8a603375d0d8ae, ELF322c3e3c..., composeca943b8d..., KNOWN1 original7..64rows, loaded/idle/authenticated/unauth401,15944slots. RecoveryidentitySHAaa5db4fa34b60cc909ecf1e8107d3821c88d430e50de723c1abbd972be609364. Новый selectedR3 lease выполнил восстановление именно R3, автоматическогоR2fallback нет.

Root replay `analyze_t1_qengine_c_hold_diagnostic_v2.py` rehashed189rawfiles/all120frozeninputs. Raw `t1-qengine-c-hold-diagnostic-v2-receipts.tar.gz` SHAc5618e0da06241e2d4e22534d52d7d4a12a510b21236faa0af071e73be1cc873; rootanalysisSHA67066adda5fd575683d0e639ab9c09e075dc412cec2a5105ea986d54a0837a9b. Next bounded experiment is C3 separate-owned phase-local ordinary heap backing versus held heap control, same7requests/PW2/math/zeroing/witness, sameELF and actualR3 recovery. Fullstartup admission price remains; no stale entries in Impl::owned, all-owner pointers published after allocation fences before owner launch, aliases cleared after whole-chain drain. Heap PASS alone would not prove ROCm fault or qualify C; negative result must lead to the next architectural direction without an endless harness loop.


## T1 C3 — ordinary heap passes bounded state diagnostic; physical steady state remains open

Actual candidate ELF `64f6440b92b2a819f525705a2edd53e9bf7e6dfe8b25ff3ce0c4e68d958eb05d`; canonical R2 source base and actual selected R3 recovery are separately pinned. CPU build45.77s, only prefill.cpp.o changed; all4prefill GPU objects/N4/eight other static libraries byteexact R2. Candidate CPU readback `t1-qengine-c-phase-heap-runtime-v3-actual/root-readback.json` SHA8046320140272fdbd6904359e90386975d47392e0286c6495a67e1fbe5032dc8.

Hardware `t1-qengine-c-phase-heap-diagnostic-v3`, run`mtp-serve-run-20261206-220026`, freshC0/N1/N1/C0; HEAP1/BACKING1/WITNESS1/KNOWN0 everywhere, onlyHOLD1→0. All28 requests generated full caps, including fouractual15635/cap512 and fourresetC04/cap256. Full input/output IDs, logical/MTP/prefix, committed/raw state and observed PP240 boundary hashes exact in21comparisons. All64witness records finite; observed before/after-retirement hashes unchanged. No nativeFAIL. Root independently rehashed230raw/127inputfiles and replayed all28nativeDONE.

Raw archive `t1-qengine-c-phase-heap-diagnostic-v3-receipts.tar.gz` SHA`f044d36d508879d0bd3142fa59d710bd36ed3c8dec71b243a884dde9106b8f88`,3370467B/230files. Root `t1-qengine-c-phase-heap-diagnostic-v3-root-analysis.json` SHA`e8f3b7d62b9403fa46082530d0ad5e9f8dc23f84de14508100b63d8d33d9bb38`; independent review SHA`68073afe56bc21f76d6e4ff01358ca74dbcbea242aaeb304f546d6846cddeb54`. job0/lease0; actualR3 healthy/auth401/loaded/idle/KNOWN1, recoveryidentity`0bfd86ae5fc8b95d2c3f23b9c22035fa75e99ec7782720416cdad25733ed43c7`.

Memory: same15944slots startup, eachowner full423624704B(404MiB) actual charge; dynamic phases requested12/8/20/20/20/20/8MiB and all4managedallocations retired tozero eachphase, matchinghipMemGetInfo deltas. This does NOT establish durablephysical404MiB saving. BothN1 external sysfs usage grows4MiB per15636-rowrepeat and8MiB at240-rowreset; held stable. Mean held-minus-dynamic observed saving after phases≈400/392/388/384/380/376/368MiB/owner. Repeatedlongphases reuse two8MiB K/Vaddresses while two2MiB scaleaddresses change; shortreset changesall4smalladdresses. Direct compatibility aliases cudaMalloc→hipMalloc/cudaFree→hipFree, no repositorypool. Driverpoolretention/fragmentation/leak vsboundedcache not yet distinguished. Rootphysicalobservation SHA`fb9dfd43277210aef3ccda2df7f8d21a42c8beb0f4b3906917c2f742b6af0bd4`.

Decision: originalVMM failures remain exact/nonfiniteFAIL and excludedfromproduction. C3 narrowsfault family but doesnotproveROCm bug; allocation/sync/address behavior differ. No speed/qualityqualification fromwitnessrun. Nextmatchedheld/phase2freshprocesses useWITNESS0, original7requests plus32identicalcoldC04/cap2; per-boundaryactualphysicalfree floor1600/2300 and native/statefailure abort withR3 recovery. NoABBA orspeedclaim fromthis memorydiscriminator. Then choose pooled/singlebacking or stopthis allocator family basedonactualplateau; continuelargePPworkspace/borrower/preparation hypotheses.

Separate memory-tail branch: `t1-memory-tail-t1-v1.draft`13filemanifest`a16b1089a26da9cfd5f7d36fd0abba93c20322394cf090579fe9374be89d04f5`; twohostfiles only, rootpatchreplay/admission/late-boundaryreview`039c34f162bd76984466580bccc654dadf6d8c0d35d05eb2af1c9f6c8fa4978b`. ThreeexistingT2donor mechanisms transplanted behindnewstrictdefaultOFFflag withoutweakeningoldT2guards. Requested/carved620430336B globally, notphysicalclaim. Rootbuilderreview`e8d892cfb28a3ed2effadd5f42b420981ade34b25e6eb86cff10744d1b04dd2a`; packet`t1-memory-tail-runtime-v1` manifest`69d321d6f95352d9c8dce7e5e5388544b6c9286f05607d29200b70318e91c695`, actualCPUbuildpending. Preparer firstfieldnameKeyError retained beforepacket/remoteexecution; corrected toexactexistingreviewkey, no guardremoved. No tailC++/hardwaregain yet.


### T1 memory-tail v2 — actual CPU build and readback PASS

Первый isolated build остановился на C++ namespace error в новых guards: `ModelFamily` объявлен в `strata`, не в `strata::core`. Failure archive `49d871abb9427ee48fee606073b67a333a1af8bff907b6f7fe9eb259f284cff9` (20 files); root `fbec942234e0bd6dfa5346034adab1a89da4b5f4fd2919ff719d351acdab91e1`. Production identity до/после совпала, PID2555241, R3 KNOWN1 healthy/idle. V1 не запускался на GPU.

В source v2 изменены только две ссылки enum; все условия admission и механизмы памяти сохранены. Manifest `135b89267204be3f962389d900147fc64e7ab1128ef9a6f03ee5b54c4e792a41`, patch `377180aaab8f71fb5c22a0de77f4163ab18048c28427e3960a902862b8e5fb89`, root review `eb9a7d4f2d9e8f150434f872e0a623263fbadb9d94585f8ad29d0ea1ac95ed82`.

Actual CPU configure/build112.38s: ELF `56d81e556cc9e77b65d32c102c8a06ad347d5fc99cccb434d200db4920fe8891`; prefill library `bea04823e26414597566378d27c6ef888bfff7339156a549fe0d4d18b3881f2f`; generate object `492358be95d78d9a7c651958c70d724766caa2c8424199a6b92b85ce3a16af59`. Full5533 source files and actual ELF/all9 libraries/all4GPU objects were independently rehashed. Only generate.cpp.o and prefill.cpp.o changed; N4/other GPU objects and eight other libraries exact R2. Before/after selected R3 identity remained `0bfd86ae5fc8b95d2c3f23b9c22035fa75e99ec7782720416cdad25733ed43c7`.

Root actual readback `t1-memory-tail-runtime-v2-actual/root-readback.json` SHA `4c643c0ea50c74c957ecac4506c974ed600510e0b6551ca1b700a3b5d408ad8e`; build receipt `b2677c1fbf498cea60aac484351e5cb8e7a2223cfdc3b2d8263db6ff3a79f667`; raw archive `40557753b17e1c26c860c13e65dd1facc2bf08a3aa10ba3a77ccd52075bd6c72`,20files. Collector preparation had a local documentary rename assertion and a consequent missing-file invocation; no remote action occurred in those failed attempts. Corrected collector completed actual readback without weakening gates. Hardware A/B is being bound to this binary and R3; physical savings, parity and performance are still pending.

C3 repeated-reset gate is active as `t1-qengine-c-phase-heap-repeat-v1`, run `mtp-serve-run-20261206-222729`: two fresh processes, original7 plus32 cold cap2 requests each. Frozen packet135files, manifest `f8c976e6a21cff9c5971f945e922320bb148be7a68a50d8a7e62fb15c240a5d3`; input archive `847698978a2588f8cf4cb97dc62ba1da8e2569b5055630a095323dcb0d747ebb`; root launch admission `47cfb08376a13ec2f172881ae3f95a051b25c8a9ffd30b887094211775ac8964`. No result is claimed before collection/replay.
