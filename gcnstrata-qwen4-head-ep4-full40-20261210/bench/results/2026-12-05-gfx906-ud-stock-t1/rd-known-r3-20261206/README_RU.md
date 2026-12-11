# Stock T1 / KNOWN R3 — квалификация перед rollout

Текущий production пока R2. Qualified policy delta: `STRATA_KNOWN_PP4=1`, исходные7..64rows, verifierwidth6/credit4. Runtime исходники не меняются. Свежая canonical main build, immutable release и actual readback следуют после этого checkpoint.

Clean append32ABBA: PP1511.90→1264.35ms (−16.37%), fullwall2441.87→2196.86ms (−10.03%), обе пары положительные;68naturalEOSoutputs не sustaineddecode. main58/state/64K/256K иpartial40/три реальныеSTOP/drain/retry/remount/reset пройдены. AgentOps full native IDs/history/toolfeedback/sources/usage exact,19turns23tools perarm. Tests-pass264.563049→261.438545s;0KNOWNhits обеих веток, поэтому это nonregression, не speedup механизма. Semantic logit21/29,SAVE16/16 exact,8 прежних ошибок сохранены.

Полные input packets и raw archives сохранены на nc-lab в `/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203` и на amude в `/home/radneon/strata-rd/ud-loopfast-20261203`. Точные пути/SHA/размеры находятся вroot analyses иcheckpoint manifest. Анализаторы воспроизводятся в указанном artifact root; raw files не перезаписывались.

P1MTP_STAGE0 отклонён поactualTG−10.75%; QEngineAcoalescing пока лишьcomponent0.8–1.7%; QEngineBR32иR8 wholeGDN отрицательны приexactFP32. QEngineCphysicallyreclaimed404MiB/owner, ноoutputFAIL блокируетpromotion. C не входитвKNOWNR3. Цель2000PP/100TG ещё не достигнута, исследование продолжается.

## Исправление интерпретации C diagnostic

`#879` в native nonfinite guard — номер issue, не количество NaN/Inf. Исходный root-analysis-v1 сохранён; использовать `t1-qengine-c-stage-prefix-diagnostic-v1-root-analysis-v2.json` (SHAcfaeec42b099d0c47f12c296c4ba96fdd8e5493f2ff52a475d5ab93ec7c96461). Raw failure,0outputs и все6preceding exact comparisons неизменны.
